"""Summarize an ICL sweep (output of sweep_icl.py)

  python src/analyze_sweep.py --in results/sweep_main [--out results/sweep_main/analysis]

For every strategy and shot count k it reports, both RAW and CALIBRATED:
  - accuracy and macro-F1, mean and std over seeds, bootstrap 95% CI over eval clips
  - per-genre recall (the quantity behind the per-genre curves)
  - how often each genre is predicted (to show label bias)
  - "shots needed": smallest k at which a genre reaches 90% of its best recall in the sweep

CALIBRATED = subtract each genre's mean log-probability over the eval set (per strategy/seed/k)
before taking the argmax.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from icl_common import summarize


def load_runs(in_dir):
    """{(strategy, seed, k): rows sorted by eval_idx}; duplicate eval_idx keep the last row."""
    runs = {}
    for p in sorted(Path(in_dir).glob("*_s*_k*.jsonl")):
        rows = {}
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r["eval_idx"]] = r
        if rows:
            first = next(iter(rows.values()))
            runs[(first["strategy"], first["seed"], first["k"])] = [rows[i] for i in sorted(rows)]
    return runs


def predictions(rows, names, calibrated):
    L = np.array([[r["logp"][g] for g in names] for r in rows])
    if calibrated:
        L = L - L.mean(axis=0, keepdims=True)
    return [names[i] for i in L.argmax(axis=1)]


def bootstrap_ci(C, n_boot=2000, seed=0):
    """95% CI of mean accuracy, resampling eval clips (columns of C: seeds x clips, 0/1)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C.shape[1], size=(n_boot, C.shape[1]))
    means = C[:, idx].mean(axis=(0, 2))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze(in_dir, out_dir=None, n_boot=2000):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir) if out_dir else in_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(in_dir)
    if not runs:
        raise SystemExit(f"no *_s*_k*.jsonl files in {in_dir}")
    full = max(len(v) for v in runs.values())
    names = list(next(iter(runs.values()))[0]["logp"])
    ref_idx = [r["eval_idx"] for r in max(runs.values(), key=len)]
    kept = {}
    for key, rows in runs.items():
        if [r["eval_idx"] for r in rows] == ref_idx:
            kept[key] = rows
        else:
            print(f"warning: skipping incomplete run {key}: {len(rows)}/{full} clips")

    cell = defaultdict(dict)  # (strategy, calibrated, k) -> seed -> dict
    for (strategy, seed, k), rows in kept.items():
        labels = np.array([r["label"] for r in rows])
        for cal in (False, True):
            preds = np.array(predictions(rows, names, cal))
            cell[(strategy, cal, k)][seed] = dict(
                correct=(preds == labels).astype(float), preds=preds, labels=labels,
                summ=summarize([dict(pred=p, label=l) for p, l in zip(preds, labels)], names))

    summary, per_genre, pred_dist = [], [], []
    for (strategy, cal, k), seeds in sorted(cell.items()):
        S = [seeds[s] for s in sorted(seeds)]
        C = np.stack([s["correct"] for s in S])
        acc = [s["summ"]["accuracy"] for s in S]
        f1 = [s["summ"]["macro_f1"] for s in S]
        lo, hi = bootstrap_ci(C, n_boot)
        summary.append(dict(strategy=strategy, calibrated=int(cal), k=k, n_seeds=len(S), n_eval=C.shape[1],
                            acc_mean=np.mean(acc), acc_std=np.std(acc), f1_mean=np.mean(f1), f1_std=np.std(f1),
                            acc_ci_lo=lo, acc_ci_hi=hi))
        for g in names:
            rec = [float(s["correct"][s["labels"] == g].mean()) if (s["labels"] == g).any() else np.nan for s in S]
            share = [float((s["preds"] == g).mean()) for s in S]
            n_true = int((S[0]["labels"] == g).sum())
            per_genre.append(dict(strategy=strategy, calibrated=int(cal), k=k, genre=g, n_true=n_true,
                                  recall_mean=np.nanmean(rec), recall_std=np.nanstd(rec)))
            pred_dist.append(dict(strategy=strategy, calibrated=int(cal), k=k, genre=g,
                                  pred_share_mean=np.mean(share), true_share=n_true / C.shape[1]))

    needed = []  # smallest k reaching 90% of the genre's best recall
    by = defaultdict(list)
    for r in per_genre:
        by[(r["strategy"], r["calibrated"], r["genre"])].append((r["k"], r["recall_mean"]))
    for (strategy, cal, g), pts in sorted(by.items()):
        pts.sort()
        best = max(v for _, v in pts)
        k_need = next((k for k, v in pts if best > 0 and v >= 0.9 * best), None)
        needed.append(dict(strategy=strategy, calibrated=cal, genre=g, best_recall=best, shots_needed=k_need))

    def write(name, rows):
        with (out_dir / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write("summary.csv", summary)
    write("per_genre.csv", per_genre)
    write("prediction_distribution.csv", pred_dist)
    write("shots_needed.csv", needed)

    print(f"{len(kept)} complete runs, {full} eval clips each, genres: {names}\n")
    print(f"{'strategy':9} {'cal':3} {'k':>3}  {'acc (mean±std)':16} {'95% CI':14} {'macroF1':8}")
    for r in summary:
        print(f"{r['strategy']:9} {'yes' if r['calibrated'] else 'no':3} {r['k']:>3}  "
              f"{r['acc_mean']:.3f} ± {r['acc_std']:.3f}   [{r['acc_ci_lo']:.3f},{r['acc_ci_hi']:.3f}]  {r['f1_mean']:.3f}")
    print(f"\nchance = {1 / len(names):.3f}. Wrote CSVs to {out_dir}")
    make_plots(summary, per_genre, out_dir, names)
    return summary, per_genre, pred_dist, needed


def make_plots(summary, per_genre, out_dir, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed (pip install matplotlib); skipped plots")
        return
    ks = sorted({r["k"] for r in summary})
    strategies = sorted({r["strategy"] for r in summary})
    colors = dict(zip(strategies, ["#1f77b4", "#d55e00", "#009e73", "#cc79a7"]))

    def xaxis(ax):
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("shots (k)")

    fig, ax = plt.subplots(figsize=(6, 4))
    for s in strategies:
        for cal in (0, 1):
            rows = sorted((r for r in summary if r["strategy"] == s and r["calibrated"] == cal), key=lambda r: r["k"])
            if not rows:
                continue
            x = [r["k"] for r in rows]
            ax.plot(x, [r["acc_mean"] for r in rows], marker="o", color=colors[s], ls="--" if cal else "-",
                    label=f"{s}, {'calibrated' if cal else 'raw'}")
            ax.fill_between(x, [r["acc_ci_lo"] for r in rows], [r["acc_ci_hi"] for r in rows], color=colors[s], alpha=0.10)
    ax.axhline(1 / len(names), color="grey", ls=":", label="chance")
    xaxis(ax)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Accuracy vs. number of shots (band: 95% CI over eval clips)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_shots.png", dpi=200)
    plt.close(fig)

    s0 = "balanced" if "balanced" in strategies else strategies[0]
    fig, axes = plt.subplots(2, (len(names) + 1) // 2, figsize=(11, 5), sharey=True)
    for ax, g in zip(axes.ravel(), names):
        for cal in (0, 1):
            rows = sorted((r for r in per_genre if r["strategy"] == s0 and r["calibrated"] == cal and r["genre"] == g),
                          key=lambda r: r["k"])
            ax.plot([r["k"] for r in rows], [r["recall_mean"] for r in rows], marker="o", ms=3,
                    color=colors[s0], ls="--" if cal else "-", label="calibrated" if cal else "raw")
        ax.set_title(g, fontsize=9)
        ax.set_ylim(0, 1)
        xaxis(ax)
        ax.set_xlabel("")
    axes.ravel()[0].legend(fontsize=7)
    fig.supxlabel("shots (k)")
    fig.supylabel(f"recall ({s0} sampling)")
    fig.tight_layout()
    fig.savefig(out_dir / "per_genre_recall.png", dpi=200)
    plt.close(fig)
    print("Wrote accuracy_vs_shots.png and per_genre_recall.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_dir", required=True, help="sweep output folder")
    p.add_argument("--out", default=None, help="default: <in>/analysis")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    analyze(a.in_dir, a.out, a.n_boot)
