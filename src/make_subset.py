"""Build a small, genre-balanced, pre-cropped FMA subset for ICL.

Final dataset (default): rpmon/fma-genre-classification (FMA-small, 8 genres, one
label per track, train/validation splits). Demonstration clips are drawn from
`train` and evaluation clips from `validation`, so the two never interact.

  python src/make_subset.py --out data/fma_final

A single-split dataset also works (e.g. the earlier benjamin-paine copy, which
needs filtering). Pool and eval are then drawn from the same split, disjointly:

  python src/make_subset.py --dataset benjamin-paine/free-music-archive-small --out data/fma_subset

Audio is decoded with soundfile (no torchcodec/FFmpeg); `pip install librosa`
"""
import argparse
import random
from collections import Counter, defaultdict

from datasets import Audio, Dataset, DatasetDict, Features, Value, load_dataset

try:
    from datasets import Sequence as _Seq
except ImportError:
    from datasets import List as _Seq

from icl_common import ensure_single_genre, get_label_names, labels_to_names, to_array

SR = 16000
FEATURES = Features({
    "audio": {"array": _Seq(Value("float32")), "sampling_rate": Value("int32")},
    "genre": Value("string"),
})


def genre_labels(ds) -> list[str]:
    """Genre name (string) for every row, whether the column is a ClassLabel or strings."""
    return labels_to_names(ds["genre"], get_label_names(ds))


def draw(labels, per_genre: int, seed: int) -> list[int]:
    """Row indices: per_genre random rows of every genre, shuffled so a prefix covers all genres."""
    by_g = defaultdict(list)
    for i, g in enumerate(labels):
        by_g[g].append(i)
    rng = random.Random(seed)
    out = []
    for g in sorted(by_g):
        idx = by_g[g][:]
        rng.shuffle(idx)
        if len(idx) < per_genre:
            print(f"  note: {g} has only {len(idx)} tracks (wanted {per_genre})")
        out += idx[:per_genre]
    rng.shuffle(out)
    return out


def plan(labels, per_pool: int, per_eval: int, seed: int):
    """Single-split case: disjoint pool and eval indices from the same rows, class-balanced."""
    by_g = defaultdict(list)
    for i, g in enumerate(labels):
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


def materialize(ds, labels, idxs, seconds: float, name: str) -> Dataset:
    rows, skipped = [], 0
    for n, i in enumerate(idxs):
        try:
            arr = to_array(ds[i]["audio"], SR, seconds)
        except Exception as e:  # a few FMA mp3s are corrupt
            skipped += 1
            if skipped <= 3:
                print(f"  skip row {i}: {type(e).__name__}: {e}")
            continue
        rows.append({"audio": {"array": arr, "sampling_rate": SR}, "genre": labels[i]})
        if (n + 1) % 50 == 0:
            print(f"  {name}: {n + 1}/{len(idxs)}")
    print(f"{name}: {len(rows)} clips ({skipped} skipped), {dict(Counter(r['genre'] for r in rows))}")
    if skipped > max(3, 0.1 * len(idxs)):
        raise RuntimeError(f"{skipped}/{len(idxs)} clips failed to decode; this is a setup problem "
                           "(soundfile/librosa), not corrupt files. See the errors above.")
    return Dataset.from_list(rows, features=FEATURES)


def build_subset(dd, *, per_pool: int, per_eval: int, seconds: float, seed: int = 42,
                 train_split: str = "train", eval_split: str = "validation") -> DatasetDict:
    if eval_split in dd:  # two real splits (rpmon): pool from train, eval from validation
        pool_ds = ensure_single_genre(dd[train_split])
        eval_ds = ensure_single_genre(dd[eval_split])
        pool_lab, eval_lab = genre_labels(pool_ds), genre_labels(eval_ds)
        pool_idx = draw(pool_lab, per_pool, seed)
        eval_idx = draw(eval_lab, per_eval, seed + 1)
    else:  # one split: carve disjoint pool and eval out of it
        print(f"No '{eval_split}' split; drawing pool and eval from '{train_split}'.")
        pool_ds = eval_ds = ensure_single_genre(dd[train_split])
        pool_lab = eval_lab = genre_labels(pool_ds)
        pool_idx, eval_idx = plan(pool_lab, per_pool, per_eval, seed)
    pool_ds = pool_ds.cast_column("audio", Audio(decode=False))  # raw bytes; decoded with soundfile
    eval_ds = eval_ds.cast_column("audio", Audio(decode=False))
    return DatasetDict({
        "train": materialize(pool_ds, pool_lab, pool_idx, seconds, "train"),
        "eval": materialize(eval_ds, eval_lab, eval_idx, seconds, "eval"),
    })


def main(a):
    out = build_subset(load_dataset(a.dataset), per_pool=a.per_genre_pool, per_eval=a.per_genre_eval,
                       seconds=a.seconds, seed=a.seed, train_split=a.train_split, eval_split=a.eval_split)
    out.save_to_disk(a.out)
    print(f"saved to {a.out}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="rpmon/fma-genre-classification")
    p.add_argument("--out", default="data/fma_final")
    p.add_argument("--train-split", default="train", help="split the demonstration pool is drawn from")
    p.add_argument("--eval-split", default="validation", help="split the eval clips are drawn from")
    p.add_argument("--per-genre-pool", type=int, default=40, help="demo pool clips per genre")
    p.add_argument("--per-genre-eval", type=int, default=25, help="eval clips per genre")
    p.add_argument("--seconds", type=float, default=10.0, help="center-crop length stored; the sweep's --clip-seconds can only shorten it")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
