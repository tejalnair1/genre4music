"""Model-free helpers for true in-context-learning (ICL) genre classification.
"""
import random
from typing import Any, Sequence

INSTRUCTION = (
    "You are a music genre classifier. The possible genres are: {labels}. "
    "Each audio clip is followed by its correct genre. "
    "For the final clip, answer with only the genre name."
)
QUESTION = "What is the genre of this clip?"
# Abstract-label idea: genre names are replaced by single letters, so the mapping can only come from the demos.
INSTRUCTION_ABSTRACT = (
    "You are a music clip classifier. The possible labels are: {labels}. "
    "Each audio clip is followed by its correct label. "
    "For the final clip, answer with only the label."
)
LETTERS = list("ABCDEFGH")


# labels
# The 8 top-level genres of FMA-small.
TOP_GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop",
              "Instrumental", "International", "Pop", "Rock"]


def _norm(s: str) -> str:
    """'Hip-Hop' and 'hiphop' (both exist in FMA's label list) normalize equally."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def ensure_single_genre(ds, top: Sequence[str] = TOP_GENRES, verbose: bool = True):
    """Return ds with a single-string `genre` column.

    The HF FMA dataset has a multi-label `genres` column (list of ClassLabel ids,
    164 names incl. sub-genres), not `genre`. We keep only tracks that carry
    exactly ONE of the top-level genres in `top` and use it as the label.
    Tracks with none or several are dropped (counts are printed).
    """
    cols = ds.column_names
    if "genre" in cols:
        return ds
    if "genres" not in cols:
        raise KeyError(f"No 'genre' or 'genres' column; columns are {cols}")
    inner = getattr(ds.features["genres"], "feature", None)
    id2name = list(inner.names) if hasattr(inner, "names") else None
    want = {_norm(t): t for t in top}

    keep, labels, none, multi = [], [], 0, 0
    for i, g in enumerate(ds["genres"]):  # reads only this column, no audio decoding
        names = [id2name[x] if (id2name and isinstance(x, int)) else str(x) for x in g]
        hits = {want[_norm(n)] for n in names if _norm(n) in want}
        if len(hits) == 1:
            keep.append(i); labels.append(next(iter(hits)))
        elif hits:
            multi += 1
        else:
            none += 1
    if not keep:
        raise ValueError("No track has exactly one top-level genre; check TOP_GENRES vs. the dataset's label names")
    if verbose:
        from collections import Counter
        print(f"genre filter: kept {len(keep)}/{len(ds)} tracks "
              f"(dropped {none} with no top-level genre, {multi} with several). "
              f"Counts: {dict(Counter(labels))}")
    return ds.select(keep).add_column("genre", labels)


def get_label_names(ds) -> list[str]:
    """Return genre names. Works for ClassLabel columns and plain string columns."""
    feat = ds.features["genre"]
    if hasattr(feat, "names"):
        return list(feat.names)
    return sorted(set(ds["genre"]))


def labels_to_names(raw_labels: Sequence[Any], names: list[str]) -> list[str]:
    """Map raw labels (ints or strings) to genre-name strings."""
    return [names[l] if isinstance(l, int) else str(l) for l in raw_labels]


# sampling
def shot_order(labels: Sequence[str], seed: int, strategy: str) -> list[int]:
    """A full ordering of pool indices - the first k are the k-shot demos.

    strategy:
      "random"   - uniform random permutation of the pool
      "balanced" - round-robin over classes (as class-balanced as k allows)
    """
    rng = random.Random(seed)
    if strategy == "random":
        idx = list(range(len(labels)))
        rng.shuffle(idx)
        return idx
    if strategy == "balanced": # do round-robin style
        by_class: dict[str, list[int]] = {}
        for i, l in enumerate(labels):
            by_class.setdefault(l, []).append(i)
        classes = sorted(by_class)
        rng.shuffle(classes)
        for c in classes:
            rng.shuffle(by_class[c])
        order: list[int] = []
        depth = 0
        while len(order) < len(labels):
            for c in classes:
                if depth < len(by_class[c]):
                    order.append(by_class[c][depth])
            depth += 1
        return order
    raise ValueError(f"unknown strategy {strategy!r} (use 'random' or 'balanced')")


def pick_demos(labels: Sequence[str], k: int, seed: int, strategy: str) -> list[int]:
    """Pool indices of the k demos, in the order they appear in the prompt.

    Then reshuffle them. balanced shots would appear as rock, pop, folk in repeating cycle. 
    so we need to mix up order effects with shot count
    """
    demos = shot_order(labels, seed, strategy)[:k]
    random.Random(f"{seed}-{k}").shuffle(demos)
    return demos


# label control (what do the demo labels contribute?)
def shift_map(names: Sequence[str], seed: int) -> dict[str, str]:
    """Fixed derangement of the genre names: genre g is always shown as shift_map[g] != g."""
    rng = random.Random(f"{seed}-shift")
    perm = list(names)
    while True:
        rng.shuffle(perm)
        if all(a != b for a, b in zip(names, perm)):
            return dict(zip(names, perm))


def abstract_map(names: Sequence[str], seed: int) -> dict[str, str]:
    """Genre -> letter, random one-to-one mapping."""
    letters = LETTERS[:len(names)]
    random.Random(f"{seed}-abstract").shuffle(letters)
    return dict(zip(names, letters))


def corrupt_labels(demo_labels: Sequence[str], names: Sequence[str], mode: str, seed: int, k: int) -> list[str]:
    """Demo labels under a label mode (audio is never changed) are corrupted.

      "true"       - correct labels
      "flip<p>"    - a fraction p of the demos (chosen at random) get a different, random genre, e.g. flip0.5
      "wrong"      - same as flip1.0: every demo is mislabeled
      "shift"      - every demo is mislabeled, consistently: genre g is always called shift_map[g]
    ("abstract" changes the label names, not the labels, so the sweep handles it separately.)
    """
    labels = list(demo_labels)
    if mode == "true":
        return labels
    if mode == "shift":
        m = shift_map(names, seed)
        return [m[l] for l in labels]
    if mode == "wrong":
        mode = "flip1.0"
    if mode.startswith("flip"):
        frac = float(mode[4:])
        if not 0 <= frac <= 1:
            raise ValueError(f"flip fraction must be in [0, 1]: {mode!r}")
        rng = random.Random(f"{seed}-{k}-{mode}")
        for i in rng.sample(range(len(labels)), round(frac * len(labels))):
            labels[i] = rng.choice([g for g in names if g != labels[i]])
        return labels
    raise ValueError(f"unknown label mode {mode!r} (true, flip<p>, wrong, shift, abstract)")


#  prompt
def build_conversation(
    demo_labels: Sequence[str], label_names: Sequence[str], instruction: str = INSTRUCTION
) -> list[dict]:
    """Chat-format few-shot conversation with audio placeholders.

    Audio arrays are passed to the processor separately, in order:
    [demo_1, ..., demo_k, query]. Returns a conversation with k demo turns
    followed by the query turn.
    """
    audio = {"type": "audio", "audio_url": "placeholder"}
    conv: list[dict] = []
    first = True
    for lab in demo_labels:
        content = []
        if first: # instruction and genre list
            content.append({"type": "text", "text": instruction.format(labels=", ".join(label_names))})
            first = False
        content += [audio, {"type": "text", "text": QUESTION}]
        conv.append({"role": "user", "content": content}) # each demo is user turn
        conv.append({"role": "assistant", "content": lab}) # and an assistant turn which has genre name
    q = []
    if first:  # zero-shot: instruction goes in the query turn
        q.append({"type": "text", "text": instruction.format(labels=", ".join(label_names))})
    q += [audio, {"type": "text", "text": QUESTION}] # query 
    conv.append({"role": "user", "content": q})
    return conv


# audio
def crop_position(pos) -> float:
    """"start" -> 0, "center" -> 0.5, "end" -> 1 (or a number in [0, 1]): where the crop sits in the clip."""
    named = {"start": 0.0, "center": 0.5, "end": 1.0}
    v = named[pos] if pos in named else float(pos)
    if not 0 <= v <= 1:
        raise ValueError(f"crop position must be start, center, end or a number in [0, 1]: {pos!r}")
    return v


def to_array(audio: Any, target_sr: int, seconds: float | None, where: float = 0.5):
    """Decode an HF audio cell to a mono float32 array at target_sr, cropped to `seconds`
    (where = 0 start of the clip, 0.5 center, 1 end).
    """
    import numpy as np

    if isinstance(audio, dict) and audio.get("bytes"):
        # Audio(decode=False) cell: raw file bytes. Decoded with soundfile, so no
        # torchcodec/FFmpeg is needed (libsndfile reads mp3/wav/flac).
        import io
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
        arr = data.mean(axis=1)
    elif isinstance(audio, dict) and "array" in audio:
        arr, sr = np.asarray(audio["array"], dtype=np.float32), audio["sampling_rate"]
    elif hasattr(audio, "get_all_samples"):
        s = audio.get_all_samples()
        arr, sr = s.data.float().mean(0).numpy(), s.sample_rate
    else:
        raise TypeError(f"unsupported audio cell type: {type(audio)}")
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] < arr.shape[-1] else -1)
    if sr != target_sr:
        import librosa 
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr) # resample from librosa if needed
    if seconds is not None:
        n = int(seconds * target_sr)
        if len(arr) > n:
            start = int((len(arr) - n) * where)
            arr = arr[start:start + n]
    return arr


# metrics
def summarize(rows: list[dict], label_names: Sequence[str]) -> dict:
    """Accuracy, macro-F1 and per-genre recall from prediction rows."""
    correct = sum(r["pred"] == r["label"] for r in rows)
    per_class, f1s = {}, []
    for c in label_names:
        tp = sum(r["pred"] == c and r["label"] == c for r in rows)
        fp = sum(r["pred"] == c and r["label"] != c for r in rows)
        fn = sum(r["pred"] != c and r["label"] == c for r in rows)
        support = tp + fn
        per_class[c] = tp / support if support else None
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return {
        "n": len(rows),
        "accuracy": correct / len(rows) if rows else float("nan"),
        "macro_f1": sum(f1s) / len(f1s),
        "per_genre_recall": per_class,
    }
