"""True ICL genre classification: k labeled clips go in the prompt, no training.

Smoke test:
  python src/run_icl.py --data-path <dataset> --shots 0 4 --seeds 0 --max-eval 40 \
      --clip-seconds 10 --out results/smoke.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset, load_from_disk
from tqdm import tqdm

from icl_common import (build_conversation, ensure_single_genre, get_label_names, labels_to_names,
                        pick_demos, summarize, to_array)


def load_splits(path: str, train_split: str, eval_split: str, seed: int = 42, eval_frac: float = 0.1):
    ds = load_from_disk(path) if Path(path).exists() else load_dataset(path)
    if eval_split not in ds:  # e.g. the raw FMA dataset only has "train"
        print(f"No '{eval_split}' split found; holding out {eval_frac:.0%} of '{train_split}' (seed={seed}).")
        parts = ds[train_split].train_test_split(test_size=eval_frac, seed=seed)
        ds = {train_split: parts["train"], eval_split: parts["test"]}
    return ds


def main(a):
    ds = load_splits(a.data_path, a.train_split, a.eval_split)
    pool = ensure_single_genre(ds[a.train_split])
    evalset = ensure_single_genre(ds[a.eval_split])
    names = get_label_names(pool)
    pool_labels = labels_to_names(pool["genre"], names)
    if a.max_eval:
        evalset = evalset.select(range(min(a.max_eval, len(evalset))))
    eval_labels = labels_to_names(evalset["genre"], names)
    print(f"{len(names)} genres: {names}\npool={len(pool)} eval={len(evalset)}")

    from icl_qwen import QwenAudioICL
    model = QwenAudioICL(names, a.model_id, a.load_4bit, a.processor_id)

    audio_cache: dict[tuple[str, int], object] = {}
    def clip(split_name, split, i):
        key = (split_name, i)
        if key not in audio_cache:
            audio_cache[key] = to_array(split[i]["audio"], model.sr, a.clip_seconds)
        return audio_cache[key]

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    results = defaultdict(list)
    with out.open("w") as f:
        for seed in a.seeds:
            for k in a.shots:
                demos = pick_demos(pool_labels, k, seed, a.strategy)
                conv = build_conversation([pool_labels[i] for i in demos], names)
                demo_audio = [clip("pool", pool, i) for i in demos]
                for j in tqdm(range(len(evalset)), desc=f"k={k} seed={seed}"):
                    logp, ntok = model.score(conv, demo_audio + [clip("eval", evalset, j)])
                    pred = names[max(range(len(names)), key=logp.__getitem__)]
                    row = dict(k=k, seed=seed, strategy=a.strategy, eval_idx=j,
                               label=eval_labels[j], pred=pred, prompt_tokens=ntok,
                               logp=dict(zip(names, logp)))
                    results[(k, seed)].append(row)
                    f.write(json.dumps(row) + "\n")
                s = summarize(results[(k, seed)], names)
                print(f"k={k:>2} seed={seed} acc={s['accuracy']:.3f} macroF1={s['macro_f1']:.3f} "
                      f"tokens={ntok}  (chance={1/len(names):.3f})")
                audio_cache = {kk: v for kk, v in audio_cache.items() if kk[0] == "eval"}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True, help="Local dir (load_from_disk) or HF dataset id with train/eval splits")
    p.add_argument("--train-split", default="train", help="Split the demonstrations are drawn from")
    p.add_argument("--eval-split", default="eval")
    p.add_argument("--model-id", default="Qwen/Qwen2-Audio-7B-Instruct")
    p.add_argument("--processor-id", default=None, help="Processor/tokenizer repo if different from --model-id (e.g. Qwen/Qwen2-Audio-7B-Instruct for a community quant)")
    p.add_argument("--shots", type=int, nargs="+", default=[0, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--strategy", choices=["random", "balanced"], default="balanced")
    p.add_argument("--clip-seconds", type=float, default=10.0,
                   help="Center-crop every clip to this length. ~25 audio tokens/s, so (k+1)*seconds*25 must fit the context window")
    p.add_argument("--max-eval", type=int, default=None)
    p.add_argument("--load-4bit", action="store_true", help="bitsandbytes 4-bit, ~6 GB instead of ~16 GB")
    p.add_argument("--out", default="results/icl.jsonl")
    main(p.parse_args())
