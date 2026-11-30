"""ICL sweep over shots x seeds x sampling strategies.

  python src/sweep_icl.py --data-path data/fma_final --shots 0 1 2 4 8 --seeds 0 1 2 \
      --strategies balanced random --clip-seconds 5 --out-dir results/sweep_main


Crop positions: --crops center:end start:start (demo crop : query crop); needs data from make_subset.py --seconds 30.
Label control (what do the demo labels contribute?), e.g. add
      --label-modes flip0.5 wrong shift abstract
Writes one JSONL file per (strategy, seed, k) into --out-dir, one line per eval clip
(with all genre log-probs). 

Then: python src/analyze_sweep.py --in results/sweep_main
"""
import argparse
import json
from pathlib import Path

from icl_common import (INSTRUCTION, INSTRUCTION_ABSTRACT, abstract_map, build_conversation, corrupt_labels,
                        crop_position, pick_demos)

META_KEYS = ("data_path", "model_id", "processor_id", "load_4bit", "clip_seconds", "max_eval")


def check_meta(out_dir: Path, meta: dict, force: bool = False) -> None:
    path = out_dir / "meta.json"
    if path.exists() and not force:
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), meta.get(k)) for k in META_KEYS if old.get(k) != meta.get(k)}
        if diff:
            raise SystemExit(f"{path} was made with different settings (old, new): {diff}\n"
                             "Use a new --out-dir, or --force to overwrite meta.json and mix results.")
    path.write_text(json.dumps(meta, indent=2, sort_keys=True))


def read_done(path: Path) -> set[int]:
    if not path.exists():
        return set()
    good, bad = [], False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            bad = True
    if bad:
        path.write_text("".join(json.dumps(r) + "\n" for r in good))
    return {r["eval_idx"] for r in good}


def run_sweep(model, names, pool_labels, pool_clip, eval_labels, eval_clip, *, shots, seeds, strategies,
              out_dir, label_modes=("true",), crops=("center:center",), max_prompt_tokens=8000,
              log=print) -> int:
    """Run all (strategy, label mode, crop, seed, k) cells; returns the number of new model queries made.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_eval, queries = len(eval_labels), 0
    try:
        from tqdm import tqdm
    except ImportError:  # tqdm is optional
        tqdm = lambda it, **kw: it
    for base in strategies:
        for mode, crop in [(m, c) for m in label_modes for c in crops]:
            dname, qname = crop.split(":")
            dpos, qpos = crop_position(dname), crop_position(qname)
            strategy = base if mode == "true" else f"{base}+{mode}"
            if crop != "center:center":
                strategy += f"@d-{dname}_q-{qname}"
            for seed in seeds:
                for k in shots:
                    if k == 0 and mode not in ("true", "abstract"):
                        continue  # no demos, so identical to the "true" k=0 run
                    if k == 0 and dname != "center":
                        continue  # no demos: same as the run with demo crop = center
                    path = out_dir / f"{strategy}_s{seed}_k{k}.jsonl"
                    done = read_done(path)
                    if len(done) >= n_eval:
                        log(f"skip   {path.name} (finished)")
                        continue
                    demos = pick_demos(pool_labels, k, seed, base)
                    true_labels = [pool_labels[i] for i in demos]
                    if mode == "abstract":  # scored labels are letters; log-probs stay in `names` order
                        amap = abstract_map(names, seed)
                        cell_names, shown = [amap[g] for g in names], [amap[l] for l in true_labels]
                        conv = build_conversation(shown, sorted(cell_names), INSTRUCTION_ABSTRACT)
                    else:
                        cell_names, shown = names, corrupt_labels(true_labels, names, mode, seed, k)
                        conv = build_conversation(shown, names, INSTRUCTION)
                    model.set_labels(cell_names)
                    n_wrong = sum(a != b for a, b in zip(shown, true_labels)) if mode != "abstract" else None
                    demo_audio = [pool_clip(i, dpos) for i in demos]
                    with path.open("a") as f:
                        for j in tqdm([j for j in range(n_eval) if j not in done], desc=path.stem):
                            logp, ntok = model.score(conv, demo_audio + [eval_clip(j, qpos)])
                            if ntok > max_prompt_tokens:
                                raise RuntimeError(
                                    f"{path.name}: prompt has {ntok} tokens (> {max_prompt_tokens}). Use a smaller --shots "
                                    "or --clip-seconds, or raise --max-prompt-tokens. Finished files are kept; re-run to resume.")
                            pred = names[max(range(len(names)), key=logp.__getitem__)]
                            f.write(json.dumps(dict(k=k, seed=seed, strategy=strategy, label_mode=mode, n_wrong=n_wrong, crop=crop,
                                                    eval_idx=j, label=eval_labels[j], pred=pred, prompt_tokens=ntok,
                                                    logp=dict(zip(names, logp)))) + "\n")
                            f.flush()
                            queries += 1
                    log(f"done   {path.name}")
    return queries


def main(a):
    from datasets import load_dataset, load_from_disk

    from icl_common import ensure_single_genre, get_label_names, labels_to_names, to_array
    from icl_qwen import QwenAudioICL

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_meta(out_dir, {k: getattr(a, k) for k in META_KEYS}, a.force)

    ds = load_from_disk(a.data_path) if Path(a.data_path).exists() else load_dataset(a.data_path)
    pool = ensure_single_genre(ds[a.train_split])
    evalset = ensure_single_genre(ds[a.eval_split])
    names = get_label_names(pool)
    pool_labels = labels_to_names(pool["genre"], names)
    if a.max_eval:
        evalset = evalset.select(range(min(a.max_eval, len(evalset))))
    eval_labels = labels_to_names(evalset["genre"], names)
    print(f"{len(names)} genres: {names}\npool={len(pool)} eval={len(evalset)} "
          f"shots={a.shots} seeds={a.seeds} strategies={a.strategies} label_modes={a.label_modes} crops={a.crops} clip={a.clip_seconds}s")

    model = QwenAudioICL(names, a.model_id, a.load_4bit, a.processor_id)
    cache: dict = {}

    def clip(tag, split):
        def get(i, pos=0.5):
            if (tag, i, pos) not in cache:
                cache[(tag, i, pos)] = to_array(split[i]["audio"], model.sr, a.clip_seconds, pos)
            return cache[(tag, i, pos)]
        return get

    n = run_sweep(model, names, pool_labels, clip("pool", pool), eval_labels, clip("eval", evalset),
                  shots=a.shots, seeds=a.seeds, strategies=a.strategies, out_dir=out_dir,
                  label_modes=a.label_modes, crops=a.crops, max_prompt_tokens=a.max_prompt_tokens)
    print(f"{n} new queries.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True, help="Folder made by make_subset.py (or an HF dataset id) with train/eval splits")
    p.add_argument("--train-split", default="train", help="split the demonstrations come from")
    p.add_argument("--eval-split", default="eval")
    p.add_argument("--model-id", default="Qwen/Qwen2-Audio-7B-Instruct")
    p.add_argument("--processor-id", default=None, help="e.g. Qwen/Qwen2-Audio-7B-Instruct when --model-id is a community quant")
    p.add_argument("--load-4bit", action="store_true", help="bitsandbytes 4-bit (not for already-quantized checkpoints)")
    p.add_argument("--shots", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--strategies", nargs="+", choices=["random", "balanced"], default=["balanced"])
    p.add_argument("--label-modes", nargs="+", default=["true"],
                   help="true | flip<p> (e.g. flip0.5) | wrong | shift | abstract; see icl_common.corrupt_labels")
    p.add_argument("--crops", nargs="+", default=["center:center"], metavar="DEMO:QUERY",
                   help="where in the stored clip the demos / the query are cropped: start, center, end or 0-1, e.g. center:end start:start. "
                        "Needs data stored longer than --clip-seconds (make_subset.py --seconds 30)")
    p.add_argument("--clip-seconds", type=float, default=5.0,
                   help="center-crop every clip to this length (~25 audio tokens/s); keep it fixed across all k")
    p.add_argument("--max-eval", type=int, default=None)
    p.add_argument("--max-prompt-tokens", type=int, default=8000, help="stop if a prompt exceeds this (Qwen2-Audio was trained on ~8k)")
    p.add_argument("--out-dir", default="results/sweep")
    p.add_argument("--force", action="store_true", help="allow mixing settings in one --out-dir")
    args = p.parse_args()
    for c in args.crops:
        for part in c.split(":"):
            crop_position(part)
    for m in args.label_modes:  # fail before loading the model
        if m != "abstract":
            corrupt_labels(["x"], ["x", "y"], m, 0, 1)
    main(args)
