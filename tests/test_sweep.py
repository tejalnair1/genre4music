import json, random, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, "src")

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

from sweep_icl import check_meta, read_done, run_sweep

NAMES = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
N_EVAL = 80
EVAL_LABELS = [NAMES[j % 8] for j in range(N_EVAL)]
POOL_LABELS = [NAMES[i % 8] for i in range(160)]


class Fake:
    """Toy model: prefers 'Instrumental' (bias) but uses the query's true label more as k grows."""
    def __init__(self, die_after=None):
        self.calls, self.die_after = 0, die_after

    def score(self, conv, audios):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after:
            raise KeyboardInterrupt
        k = len(audios) - 1
        lab, idx = audios[-1]
        rng = random.Random(f"{lab}-{idx}-{k}-{[a[1] for a in audios[:-1]]}")  # depends on which demos were shown
        logp = [rng.gauss(0, 1) for _ in NAMES]
        logp[4] += 1.5
        logp[lab] += 0.8 + 0.5 * k ** 0.5
        return logp, 100 + 300 * k


def sweep(out, model, **kw):
    args = dict(shots=[0, 2, 8], seeds=[0, 1], strategies=["balanced", "random"], out_dir=out, log=lambda *_: None)
    args.update(kw)
    return run_sweep(model, NAMES, POOL_LABELS, lambda i: [NAMES.index(POOL_LABELS[i]), i],
                     EVAL_LABELS, lambda j: [NAMES.index(EVAL_LABELS[j]), j], **args)


class TestSweep(unittest.TestCase):
    def test_full_run_and_skip_finished(self):
        with tempfile.TemporaryDirectory() as d:
            m = Fake()
            self.assertEqual(sweep(d, m), 2 * 2 * 3 * N_EVAL)
            files = sorted(Path(d).glob("*.jsonl"))
            self.assertEqual(len(files), 12)
            self.assertTrue(all(len(read_done(f)) == N_EVAL for f in files))
            self.assertEqual(sweep(d, Fake()), 0)  # nothing left to do

    def test_resume_after_crash_and_corrupt_line(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(KeyboardInterrupt):
                sweep(d, Fake(die_after=100))
            f = sorted(Path(d).glob("*.jsonl"))[-1]
            with f.open("a") as fh:
                fh.write('{"k": 0, "eval_idx": 7, "pred"')  # half-written line from the crash
            m = Fake()
            new = sweep(d, m)
            self.assertEqual(new, 2 * 2 * 3 * N_EVAL - 100)  # exactly the missing queries
            for f in Path(d).glob("*.jsonl"):
                rows = [json.loads(l) for l in f.read_text().splitlines()]
                self.assertEqual(sorted(r["eval_idx"] for r in rows), list(range(N_EVAL)))  # no gaps, no duplicates

    def test_token_guard(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "tokens"):
                sweep(d, Fake(), max_prompt_tokens=500)  # k=2 -> 700 tokens

    def test_meta_guard(self):
        with tempfile.TemporaryDirectory() as d:
            base = dict(data_path="a", model_id="m", processor_id=None, load_4bit=False, clip_seconds=5.0, max_eval=None)
            check_meta(Path(d), base)
            check_meta(Path(d), base)  # same settings: fine
            with self.assertRaises(SystemExit):
                check_meta(Path(d), {**base, "clip_seconds": 10.0})
            check_meta(Path(d), {**base, "clip_seconds": 10.0}, force=True)


@unittest.skipUnless(HAVE_NUMPY, "numpy needed")
class TestAnalyze(unittest.TestCase):
    def test_analysis_end_to_end(self):
        import csv
        from analyze_sweep import analyze
        with tempfile.TemporaryDirectory() as d:
            sweep(d, Fake())
            (Path(d) / "balanced_s9_k2.jsonl").write_text(  # an incomplete run must be skipped, not crash
                json.dumps(dict(k=2, seed=9, strategy="balanced", eval_idx=0, label="Folk", pred="Folk",
                                prompt_tokens=1, logp={g: 0.0 for g in NAMES})) + "\n")
            analyze(d, n_boot=200)
            out = Path(d) / "analysis"
            rd = lambda n: list(csv.DictReader((out / n).open()))
            summ = rd("summary.csv")
            self.assertEqual(len(summ), 2 * 2 * 3)  # strategies x raw/cal x ks
            acc = {(r["strategy"], r["calibrated"], int(r["k"])): float(r["acc_mean"]) for r in summ}
            self.assertGreater(acc[("balanced", "0", 8)], acc[("balanced", "0", 0)])      # more shots help
            self.assertGreater(acc[("balanced", "1", 0)], acc[("balanced", "0", 0)])      # calibration removes the bias
            for r in summ:
                self.assertLessEqual(float(r["acc_ci_lo"]), float(r["acc_mean"]) + 1e-9)
                self.assertGreaterEqual(float(r["acc_ci_hi"]), float(r["acc_mean"]) - 1e-9)
            share = [float(r["pred_share_mean"]) for r in rd("prediction_distribution.csv")
                     if r["strategy"] == "balanced" and r["calibrated"] == "0" and r["k"] == "0" and r["genre"] == "Instrumental"]
            self.assertGreater(share[0], 0.3)  # the bias is visible in the raw prediction distribution
            self.assertEqual(len(rd("shots_needed.csv")), 2 * 2 * 8)
            try:
                import matplotlib  # noqa: F401
                self.assertTrue((out / "accuracy_vs_shots.png").exists())
                self.assertTrue((out / "per_genre_recall.png").exists())
            except ImportError:
                pass


if __name__ == "__main__":
    unittest.main()
