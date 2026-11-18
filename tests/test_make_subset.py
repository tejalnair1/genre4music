import io, sys, unittest
sys.path.insert(0, "src")
try:
    import numpy as np, soundfile as sf, librosa  # noqa: F401
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
    OK = True
except ImportError:
    OK = False

NAMES = ["Electronic", "Folk", "Rock"]


def make(n, seed, sr):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        b = io.BytesIO()
        sf.write(b, (0.1 * rng.standard_normal((sr * 3, 2))).astype("float32"), sr, format="WAV")
        rows.append({"bytes": b.getvalue(), "path": None})
    f = Features({"audio": {"bytes": Value("binary"), "path": Value("string")}, "genre": ClassLabel(names=NAMES)})
    return Dataset.from_dict({"audio": rows, "genre": [i % 3 for i in range(n)]}, features=f)


@unittest.skipUnless(OK, "needs datasets, soundfile, librosa")
class T(unittest.TestCase):
    def test_two_splits(self):
        from make_subset import build_subset
        dd = DatasetDict({"train": make(60, 0, 22050), "validation": make(30, 1, 22050)})
        out = build_subset(dd, per_pool=6, per_eval=4, seconds=1.0, seed=1)
        self.assertEqual(len(out["train"]), 18)
        self.assertEqual(len(out["eval"]), 12)
        self.assertEqual(sorted(set(out["train"]["genre"])), NAMES)   # ClassLabel ints became names
        self.assertEqual(len(out["eval"][0]["audio"]["array"]), 16000)  # 1 s at 16 kHz
        self.assertEqual({g: out["eval"]["genre"].count(g) for g in NAMES}, {g: 4 for g in NAMES})
        self.assertEqual(len(set(out["eval"]["genre"][:6])), 3)  # prefix covers every genre

    def test_single_split(self):
        from make_subset import build_subset
        out = build_subset(DatasetDict({"train": make(90, 2, 16000)}), per_pool=5, per_eval=3, seconds=1.0)
        self.assertEqual((len(out["train"]), len(out["eval"])), (15, 9))


if __name__ == "__main__":
    unittest.main()
