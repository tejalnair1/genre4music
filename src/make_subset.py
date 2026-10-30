"""Build a small, genre-balanced, pre-cropped FMA subset (~300 MB) for ICL.

Run once, then delete the 19 GB Hugging Face caches. Afterwards, point
`run_icl.py --data-path` at the output folder.

  # reads the already-cached dataset, no network:
  HF_DATASETS_OFFLINE=1 python src/make_subset.py --out data/fma_subset
  # or, with no cache, stream shards from the hub (nothing is stored on disk):
  python src/make_subset.py --out data/fma_subset --stream

Needs `soundfile` and `librosa` (pip install librosa pulls in both); no torchcodec/FFmpeg.
"""
import argparse
import random
from collections import Counter, defaultdict

from datasets import Audio, Dataset, DatasetDict, Features, Value, load_dataset

try:  # `Sequence` is an alias of `List` in newer datasets
    from datasets import Sequence as _Seq
except ImportError:
    from datasets import List as _Seq

from icl_common import ensure_single_genre, to_array

SR = 16000
FEATURES = Features({
    "audio": {"array": _Seq(Value("float32")), "sampling_rate": Value("int32")},
    "genre": Value("string"),
})


def plan(genres, per_pool: int, per_eval: int, seed: int):
    """Pick row indices per genre. Returns (pool_idx, eval_idx), class-balanced."""
    by_g = defaultdict(list)
    for i, g in enumerate(genres):
        by_g[g].append(i)
    rng = random.Random(seed)
    pool, ev = [], []
    for g in sorted(by_g):
        idx = by_g[g][:]
        rng.shuffle(idx)
        e = min(per_eval, len(idx) // 3)  # never let eval eat the whole genre
        if e < per_eval or len(idx) < per_eval + per_pool:
            print(f"  note: {g} has only {len(idx)} tracks -> eval {e}, pool {min(per_pool, len(idx) - e)}")
        ev += idx[:e]
        pool += idx[e:e + per_pool]
    rng.shuffle(pool)  # so --max-eval N (a prefix) still covers every genre
    rng.shuffle(ev)
    return pool, ev


def materialize(ds, idxs, seconds: float, name: str) -> Dataset:
    rows, skipped = [], 0
    for n, i in enumerate(idxs):
        try:
            arr = to_array(ds[i]["audio"], SR, seconds)
        except Exception as e:  # a few FMA mp3s are corrupt
            skipped += 1
            if skipped <= 3:
                print(f"  skip row {i}: {type(e).__name__}: {e}")
            continue
        rows.append({"audio": {"array": arr, "sampling_rate": SR}, "genre": ds[i]["genre"]})
        if (n + 1) % 50 == 0:
            print(f"  {name}: {n + 1}/{len(idxs)}")
    print(f"{name}: {len(rows)} clips ({skipped} skipped), {Counter(r['genre'] for r in rows)}")
    if skipped > max(3, 0.1 * len(idxs)):
        raise RuntimeError(f"{skipped}/{len(idxs)} clips failed to decode; this is a setup problem "
                           "(torchcodec/FFmpeg/librosa), not corrupt files. See the errors above.")
    return Dataset.from_list(rows, features=FEATURES)


def main(a):
    if a.stream:
        raise SystemExit("--stream: streaming can't be indexed randomly; use the cached copy "
                         "(HF_DATASETS_OFFLINE=1) or download once without --stream.")
    ds = load_dataset(a.dataset, split="train")
    ds = ensure_single_genre(ds)
    ds = ds.cast_column("audio", Audio(decode=False))  # raw bytes; we decode with soundfile
    pool_idx, eval_idx = plan(ds["genre"], a.per_genre_pool, a.per_genre_eval, a.seed)
    out = DatasetDict({
        "train": materialize(ds, pool_idx, a.seconds, "train"),
        "eval": materialize(ds, eval_idx, a.seconds, "eval"),
    })
    out.save_to_disk(a.out)
    print(f"saved to {a.out}. Use: python src/run_icl.py --data-path {a.out} ...")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="benjamin-paine/free-music-archive-small")
    p.add_argument("--out", default="data/fma_subset")
    p.add_argument("--per-genre-pool", type=int, default=40, help="demo pool clips per genre")
    p.add_argument("--per-genre-eval", type=int, default=25, help="eval clips per genre")
    p.add_argument("--seconds", type=float, default=10.0, help="center-crop length stored; run_icl --clip-seconds can only shorten it")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stream", action="store_true")
    main(p.parse_args())
