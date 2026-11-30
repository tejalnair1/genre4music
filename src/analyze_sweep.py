"""Summarize an ICL sweep (output of sweep_icl.py)

  python src/analyze_sweep.py --in results/sweep_main [--out results/sweep_main/analysis]

For every strategy and shot count k it reports, both RAW and CALIBRATED:
  - accuracy and macro-F1, mean and std over seeds, bootstrap 95% CI over eval clips
  - per-genre recall (the quantity behind the per-genre curves)
  - how often each genre is predicted (to show label bias)
  - "shots needed": smallest k at which a genre reaches 90% of its best recall in the sweep
  - confusion matrices (confusion.csv, confusion.png): share of each true genre predicted as each genre
  - paired deltas (paired_deltas.csv): recall(k) - recall(base k) per genre and overall, with a paired bootstrap
    95% CI and p-value over eval clips (Holm-corrected across genres)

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
    # 2.5 and 97.5 percentiles of the means give a bootstrap CI for the mean accuracy
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(ps):
    """Holm-Bonferroni adjusted p-values, same order as input."""
    # formula adjusted p-values: https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method
    order = np.argsort(ps) # order[i] = index of the i-th smallest p-value
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])) # adjusted p-value for the i-th smallest p-value. 
        adj[i] = run # adjusted p-value = max of all previous adjusted p-values, to ensure monotonicity
    return list(adj)


def paired_deltas(cell, names, base_k=0, n_boot=2000, seed=0):
    """Paired bootstrap of recall(k) - recall(base_k), per genre and overall ("ALL").

    Per clip, correctness is averaged over seeds, then the k and base_k values are differenced on the same
    clips. 
    
    Clips resampled within each genre (stratified), using the same resample for every k, and
    "ALL" is the genre-size-weighted mean. 
    
    p = two-sided bootstrap p-value of delta = 0; 
    
    p_holm corrects across the genres within each (strategy, calibrated, k).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for strategy, cal in sorted({(s, c) for (s, c, _) in cell}):
        ks = sorted(k for (s, c, k) in cell if (s, c) == (strategy, cal))
        if base_k not in ks or len(ks) < 2:
            continue
        base = cell[(strategy, cal, base_k)]
        labels = next(iter(base.values()))["labels"]
        n = len(labels)
        A0 = np.mean([v["correct"] for v in base.values()], axis=0)
        groups = {g: np.flatnonzero(labels == g) for g in names}
        groups = {g: ix for g, ix in groups.items() if len(ix)}
        boot = {g: rng.integers(0, len(ix), size=(n_boot, len(ix))) for g, ix in groups.items()}
        for k in ks:
            if k == base_k:
                continue
            Ak = np.mean([v["correct"] for v in cell[(strategy, cal, k)].values()], axis=0)
            d = Ak - A0
            per, bs_all = [], np.zeros(n_boot)
            for g, ix in groups.items():
                bs = d[ix][boot[g]].mean(axis=1)
                bs_all += len(ix) / n * bs
                per.append((g, ix, bs))
            entries = [(g, ix, bs) for g, ix, bs in per] + [("ALL", np.arange(n), bs_all)]
            out = []
            for g, ix, bs in entries:
                p = min(1.0, 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (n_boot + 1))
                out.append(dict(strategy=strategy, calibrated=int(cal), k=k, base_k=base_k, genre=g, n_true=len(ix),
                                recall_base=float(A0[ix].mean()), recall_k=float(Ak[ix].mean()),
                                delta=float(d[ix].mean()), ci_lo=float(np.percentile(bs, 2.5)),
                                ci_hi=float(np.percentile(bs, 97.5)), p=p, p_holm=p))
            genre_rows = [r for r in out if r["genre"] != "ALL"]
            for r, ph in zip(genre_rows, holm([r["p"] for r in genre_rows])):
                r["p_holm"] = ph
            rows.extend(out)
    return rows


def confusion_matrices(cell, names):
    """{(strategy, calibrated, k): matrix M} with M[true, pred] = share of true-genre clips predicted as pred,
    averaged over seeds."""
    out = {}
    for key, seeds in cell.items():
        M = np.zeros((len(names), len(names)))
        for s in seeds.values():
            for i, t in enumerate(names):
                m = s["labels"] == t
                if m.any():
                    M[i] += [(s["preds"][m] == p).mean() for p in names]
        out[key] = M / len(seeds)
    return out


def analyze(in_dir, out_dir=None, n_boot=2000, base_k=0):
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
    conf = confusion_matrices(cell, names)
    write("confusion.csv", [dict(strategy=s, calibrated=int(c), k=k, true=t, pred=p, share=M[i, j])
                            for (s, c, k), M in sorted(conf.items())
                            for i, t in enumerate(names) for j, p in enumerate(names)])
    paired = paired_deltas(cell, names, base_k=base_k, n_boot=n_boot)
    if paired:
        write("paired_deltas.csv", paired)

    print(f"{len(kept)} complete runs, {full} eval clips each, genres: {names}\n")
    print(f"{'strategy':9} {'cal':3} {'k':>3}  {'acc (mean±std)':16} {'95% CI':14} {'macroF1':8}")
    for r in summary:
        print(f"{r['strategy']:9} {'yes' if r['calibrated'] else 'no':3} {r['k']:>3}  "
              f"{r['acc_mean']:.3f} ± {r['acc_std']:.3f}   [{r['acc_ci_lo']:.3f},{r['acc_ci_hi']:.3f}]  {r['f1_mean']:.3f}")
    if paired:
        print(f"\nPaired change in recall vs k={base_k}, CALIBRATED, largest k of each strategy "
              f"(95% CI over eval clips; p_holm corrects across genres):")
        print(f"{'strategy':9} {'k':>3} {'genre':14} {'base':>6} {'at k':>6} {'delta':>7}  {'95% CI':16} {'p':>6} {'p_holm':>7}")
        for strategy in sorted({r["strategy"] for r in paired}):
            kmax = max(r["k"] for r in paired if r["strategy"] == strategy)
            for r in paired:
                if r["strategy"] == strategy and r["calibrated"] and r["k"] == kmax:
                    print(f"{r['strategy']:9} {kmax:>3} {r['genre']:14} {r['recall_base']:6.3f} {r['recall_k']:6.3f} "
                          f"{r['delta']:+7.3f}  [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] {r['p']:6.3f} {r['p_holm']:7.3f}")
    for strategy in sorted({s for (s, c, _) in conf if c}):  # where does the genre that lost the most recall go?
        ks = sorted(k for (s, c, k) in conf if s == strategy and c)
        if base_k in ks and len(ks) > 1:
            k1 = ks[-1]
            A, B = conf[(strategy, True, base_k)], conf[(strategy, True, k1)]
            g = int(np.argmin(np.diag(B) - np.diag(A)))
            top = lambda M: ", ".join(f"{names[j]} {M[g, j]:.2f}" for j in np.argsort(-M[g])[:3])
            print(f"\n{strategy}, calibrated: {names[g]} lost the most recall. Top predictions for true {names[g]} clips:"
                  f"\n  k={base_k}: {top(A)}\n  k={k1}: {top(B)}")
    print(f"\nchance = {1 / len(names):.3f}. Wrote CSVs to {out_dir}")
    make_plots(summary, per_genre, out_dir, names)
    make_confusion_plot(conf, base_k, out_dir, names)
    return summary, per_genre, pred_dist, needed, paired


def make_confusion_plot(conf, base_k, out_dir, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    strategy = "balanced" if any(s == "balanced" for (s, _, _) in conf) else sorted({s for (s, _, _) in conf})[0]
    ks = sorted(k for (s, c, k) in conf if s == strategy and c)
    if base_k not in ks or len(ks) < 2:
        return
    k1 = ks[-1]
    A, B = conf[(strategy, True, base_k)], conf[(strategy, True, k1)]
    panels = [(A, f"k = {base_k}", "Blues", 0, 1), (B, f"k = {k1}", "Blues", 0, 1),
              (B - A, f"change (k = {k1}) - (k = {base_k})", "RdBu", -0.5, 0.5)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, (M, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("predicted genre")
        ax.set_title(title, fontsize=10)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{100 * M[i, j]:+.0f}" if lo < 0 else f"{100 * M[i, j]:.0f}", ha="center", va="center",
                        fontsize=7, color="white" if abs(M[i, j]) > (0.35 if lo < 0 else 0.55) else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("true genre")
    fig.suptitle(f"Calibrated, {strategy} sampling: % of each true genre's clips predicted as each genre", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "confusion.png", dpi=200)
    plt.close(fig)
    print("Wrote confusion.png")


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
        ax.set_xticklabels([str(k) for k in ks], fontsize=7)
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
    p.add_argument("--base-k", type=int, default=0, help="baseline shot count for paired deltas")
    a = p.parse_args()
    analyze(a.in_dir, a.out, a.n_boot, a.base_k)
