"""Compare control runs (label modes, crop positions) with the baseline run (true labels, center crops).

  python src/analyze_labels.py --in results/sweep_big results/sweep_labels --out results/sweep_labels/analysis

  follows   share of predictions equal to the genre the demos teach (only for the "shift" mode: genre g is
            labeled shift_map[g] in every demo. a model that learns the labels would answer shift_map[true genre])
Per-genre calibrated recall is written to label_effects_per_genre.csv.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_sweep import load_runs, predictions
from icl_common import shift_map


def boot(v, n_boot=2000, seed=0):
    """Mean and 95% bootstrap CI of v (one value per eval clip, averaged over seeds). Same resamples for equal-length v."""
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(a):
    runs = {}
    for d in a.inp:
        runs.update(load_runs(d))
    if not runs:
        raise SystemExit("no runs found")
    names = list(next(iter(runs.values()))[0]["logp"])
    ref = [r["eval_idx"] for r in max(runs.values(), key=len)]
    labels = np.array([r["label"] for r in max(runs.values(), key=len)])
    runs = {key: rows for key, rows in runs.items() if [r["eval_idx"] for r in rows] == ref}

    # per (strategy, cal, k): per-clip correctness averaged over seeds; per-clip "follows" for shift modes
    corr, follow, seeds_used = defaultdict(list), defaultdict(list), {}
    for (strategy, seed, k), rows in sorted(runs.items()):
        for cal in (False, True):
            pred = np.array(predictions(rows, names, cal))
            corr[(strategy, cal, k)].append((pred == labels).astype(float))
            if "+shift" in strategy:
                m = shift_map(names, seed)
                follow[(strategy, cal, k)].append((pred == np.array([m[l] for l in labels])).astype(float))
    corr = {key: np.mean(v, axis=0) for key, v in corr.items()}
    follow = {key: np.mean(v, axis=0) for key, v in follow.items()}
    n_seeds = defaultdict(set)
    for (strategy, seed, k) in runs:
        n_seeds[(strategy, k)].add(seed)

    base = a.base
    rows_out, per_genre = [], []
    for cal in (False, True):
        zero = corr.get((base, cal, 0))
        print(f"\n{'CALIBRATED' if cal else 'RAW'} accuracy (n={len(labels)} clips; chance 0.125)")
        print(f"{'condition':22} {'k':>3} {'seeds':>5}  {'acc [95% CI]':24} {'vs true':>18} {'vs k=0':>18} {'follows':>8}")
        for (strategy, c, k), v in sorted(corr.items(), key=lambda t: (t[0][1], t[0][2], t[0][0] != base, t[0][0])):
            if c != cal:
                continue
            acc, lo, hi = boot(v)
            t = corr.get((base, cal, k))
            d_true = boot(v - t) if t is not None and strategy != base else None
            z = corr.get((strategy, cal, 0))  # a condition's own k=0 run (abstract; a query crop) ...
            if z is None and "@d-" in strategy:  # ... or the k=0 run with the same query crop (demos are irrelevant at k=0)
                z = corr.get((strategy.split("@")[0] + "@d-center_q-" + strategy.split("_q-")[1], cal, 0))
            if z is None:
                z = zero
            d_zero = boot(v - z) if z is not None and k > 0 else None
            f = follow.get((strategy, cal, k))
            fmt = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]" if d else ""
            print(f"{strategy:22} {k:>3} {len(n_seeds[(strategy, k)]):>5}  {acc:.3f} [{lo:.3f},{hi:.3f}]   "
                  f"{fmt(d_true):>18} {fmt(d_zero):>18} {(f'{f.mean():.3f}' if f is not None else ''):>8}")
            rows_out.append(dict(condition=strategy, calibrated=int(cal), k=k, n_seeds=len(n_seeds[(strategy, k)]),
                                 acc=acc, ci_lo=lo, ci_hi=hi,
                                 d_vs_true=d_true[0] if d_true else "", d_vs_true_lo=d_true[1] if d_true else "",
                                 d_vs_true_hi=d_true[2] if d_true else "",
                                 d_vs_k0=d_zero[0] if d_zero else "", follows=float(f.mean()) if f is not None else ""))
            if cal:
                for g in names:
                    m = labels == g
                    per_genre.append(dict(condition=strategy, k=k, genre=g, recall=float(v[m].mean())))
    out = Path(a.out or a.inp[-1] + "/analysis")
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("label_effects.csv", rows_out), ("label_effects_per_genre.csv", per_genre)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"\nWrote label_effects.csv and label_effects_per_genre.csv to {out}")
    plot(rows_out, base, out)


def plot(rows, base, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted({r["k"] for r in rows if r["k"] > 0 and r["calibrated"]})
    if not ks:
        return
    conds = [base] + sorted({r["condition"] for r in rows} - {base})
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 3.8), sharey=True, squeeze=False)
    zero = [r for r in rows if r["condition"] == base and r["k"] == 0 and r["calibrated"]]
    for ax, k in zip(axes[0], ks):
        for i, c in enumerate(conds):
            r = [x for x in rows if x["condition"] == c and x["k"] == k and x["calibrated"]]
            if r:
                r = r[0]
                ax.bar(i, r["acc"], yerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color="#0A8F80" if c == base else "#8A8EA6", capsize=3)
        if zero:
            ax.axhline(zero[0]["acc"], color="black", ls=":", lw=1, label="true labels, k=0")
        ax.axhline(0.125, color="#C96A10", ls="--", lw=1, label="chance")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([c.replace("balanced+", "").replace("balanced@", "").replace("balanced", "baseline") for c in conds], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"k = {k}", fontsize=10)
    axes[0][0].set_ylabel("calibrated accuracy")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "label_effects.png", dpi=200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", nargs="+", required=True, help="folders with the true-label and label-control runs")
    p.add_argument("--out", default=None)
    p.add_argument("--base", default="balanced", help="name of the true-label condition")
    main(p.parse_args())
