"""Task 1c: ROC curves of the two Task 1a methods on one plot.

Each method keeps every parameter at its default except one key parameter:

  A (a_kmeans): the colour-score threshold t. For each t the mask is rebuilt exactly as the method
     builds it, postprocess(score >= t) (opening, largest component, hole filling), so every point
     is a mask the method can really output. Low t: fewer missed AO pixels, more false positives.
  B (b_hough): the outline scale s. The mask is the fitted ellipse scaled by s about its centre.
     s < 1 shrinks it (fewer false positives, more misses), s > 1 grows it. The fitted ellipse does
     not depend on s, so one run per image gives the whole curve. A relative scale is used rather
     than a pixel offset because AO radii in the test set range from about 50 to 400 px.

Counting: pixels of all images are pooled (micro-average), inside the valid region only (the black
augmentation padding is never AO; counting it would only add true negatives and shrink every FPR).
The default operating points (t = 0.5, s = 1) and the fusion method's operating point (Task 1b) are
marked as well.

Usage (from the project folder):
    python -m task1_segmentation.roc                 # run all 355 images, write CSVs and plots
    python -m task1_segmentation.roc --plot-only     # re-plot from the saved per-image counts
Output: results/task1/roc/ (counts.csv, curves.csv, summary.json, roc.png, roc_by_difficulty.png)
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .data import DIFFICULTIES, find_dataset, list_samples, load_image, load_mask  # noqa: E402
from .methods.a_kmeans import a_kmeans, postprocess  # noqa: E402
from .methods.b_hough import b_hough  # noqa: E402
from .methods.fusion import fusion  # noqa: E402
from .metrics import confusion  # noqa: E402
from .valid_region import valid_mask  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Parameter grids. Both run from "everything is AO" to "nothing is AO", so the curves span (1,1)-(0,0).
A_THRESHOLDS = np.round(np.r_[np.linspace(0.0, 1.0, 41), 1.01], 3)                 # default 0.5
B_SCALES = np.round(np.r_[np.linspace(0.0, 0.7, 8), np.linspace(0.75, 1.25, 11),
                          np.linspace(1.3, 2.0, 8), 2.5, 3.0, 4.0, 6.0, 10.0], 3)    # default 1.0
B_SCALES = np.r_[B_SCALES, np.inf]
A_DEFAULT, B_DEFAULT = 0.5, 1.0

# Validated categorical slots 1-3 (light mode, all-pairs): blue, orange, aqua.
COLOURS = {"A": "#257de0", "B": "#f47230", "fusion": "#00b894"}
LABELS = {"A": "A: a_kmeans (vary threshold t)", "B": "B: b_hough (vary outline scale s)",
          "fusion": "Fusion (Task 1b), default point"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- per-image counting (workers)

def _image_counts(job):
    """TP and FP at every parameter value for one image, counted inside the valid region."""
    cv2.setNumThreads(1)
    key, difficulty, image_path, mask_path = job
    image, gt = load_image(image_path), load_mask(mask_path)
    valid = valid_mask(image)
    g = gt[valid]
    n_pos, n_neg = int(g.sum()), int((~g).sum())

    res_a = a_kmeans(image)
    a_tp, a_fp = [], []
    for t in A_THRESHOLDS:
        m = postprocess(res_a.score >= t, valid)[valid]
        a_tp.append(int(np.count_nonzero(m & g)))
        a_fp.append(int(np.count_nonzero(m & ~g)))

    res_b = b_hough(image)
    rho = 1.0 - res_b.score[valid].astype(np.float64)      # normalised elliptical radius
    b_tp = np.searchsorted(np.sort(rho[g]), B_SCALES, side="right")
    b_fp = np.searchsorted(np.sort(rho[~g]), B_SCALES, side="right")

    # The default points must reproduce the methods' own masks exactly.
    ia, ib = int(np.flatnonzero(A_THRESHOLDS == A_DEFAULT)[0]), int(np.flatnonzero(B_SCALES == B_DEFAULT)[0])
    ca, cb = confusion(res_a.mask, gt, valid), confusion(res_b.mask, gt, valid)
    assert (ca.tp, ca.fp) == (a_tp[ia], a_fp[ia]), f"{key}: A default point mismatch"
    assert (cb.tp, cb.fp) == (b_tp[ib], b_fp[ib]), f"{key}: B default point mismatch"

    cf = confusion(fusion(image).mask, gt, valid)
    return {"key": key, "difficulty": difficulty, "n_pos": n_pos, "n_neg": n_neg,
            "A": (a_tp, a_fp), "B": (b_tp.tolist(), b_fp.tolist()), "fusion": ([cf.tp], [cf.fp])}


def collect(samples, workers):
    jobs = [(s.key, s.difficulty, s.image_path, s.mask_path) for s in samples]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for n, r in enumerate(pool.map(_image_counts, jobs, chunksize=2), 1):
            rows.append(r)
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} images, {time.time() - t0:.0f}s", flush=True)
    return rows


def params_of(method):
    return {"A": A_THRESHOLDS, "B": B_SCALES, "fusion": np.array([np.nan])}[method]


def save_counts(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "param", "key", "difficulty", "tp", "fp", "n_pos", "n_neg"])
        for r in rows:
            for m in ("A", "B", "fusion"):
                for p, tp, fp in zip(params_of(m), *r[m]):
                    w.writerow([m, p, r["key"], r["difficulty"], tp, fp, r["n_pos"], r["n_neg"]])


def load_counts(path):
    """-> {method: {difficulty: (tp[n_param], fp[n_param], n_pos, n_neg)}} summed over images."""
    acc = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            m, d = row["method"], row["difficulty"]
            i = 0 if m == "fusion" else int(np.flatnonzero(params_of(m) == float(row["param"]))[0])
            n = len(params_of(m))
            tp, fp, np_, nn = acc.setdefault(m, {}).setdefault(d, [np.zeros(n), np.zeros(n), {}, {}])
            tp[i] += int(row["tp"])
            fp[i] += int(row["fp"])
            np_[row["key"]], nn[row["key"]] = int(row["n_pos"]), int(row["n_neg"])
    return {m: {d: (v[0], v[1], sum(v[2].values()), sum(v[3].values())) for d, v in per.items()}
            for m, per in acc.items()}


def pooled(counts, method, difficulties):
    parts = [counts[method][d] for d in difficulties if d in counts[method]]
    tp = sum(p[0] for p in parts)
    fp = sum(p[1] for p in parts)
    n_pos = sum(p[2] for p in parts)
    n_neg = sum(p[3] for p in parts)
    tpr, fpr = tp / n_pos, fp / n_neg
    iou = tp / (tp + fp + (n_pos - tp))
    return fpr, tpr, iou


def auc(fpr, tpr):
    """Trapezoidal area along the parameter order (points run from (1,1) to (0,0))."""
    order = np.argsort(fpr, kind="stable")
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(tpr[order], fpr[order]))


def summarise(counts):
    out = {"counting": "pooled pixels of all images, valid (non-padding) region only",
           "A_param": "colour-score threshold t (default 0.5)", "B_param": "outline scale s (default 1.0)"}
    table = []
    for diff in (*DIFFICULTIES, "All"):
        ds = DIFFICULTIES if diff == "All" else (diff,)
        for m in ("A", "B"):
            fpr, tpr, iou = pooled(counts, m, ds)
            ps = params_of(m)
            j = tpr - fpr
            ib, idef, ii = int(np.argmax(j)), int(np.flatnonzero(ps == (A_DEFAULT if m == "A" else B_DEFAULT))[0]), \
                int(np.argmax(iou))
            # A's parameter runs from loose to strict (rates fall), B's from small to large (rates rise).
            sign = -1.0 if m == "A" else 1.0
            non_mono = int(np.sum(sign * np.diff(fpr) < -1e-12) + np.sum(sign * np.diff(tpr) < -1e-12))
            table.append({"subset": diff, "method": m, "auc": round(auc(fpr, tpr), 4),
                          "default_param": float(ps[idef]), "default_tpr": round(float(tpr[idef]), 4),
                          "default_fpr": round(float(fpr[idef]), 4), "default_pooled_iou": round(float(iou[idef]), 4),
                          "best_j_param": float(ps[ib]), "best_j": round(float(j[ib]), 4),
                          "best_j_tpr": round(float(tpr[ib]), 4), "best_j_fpr": round(float(fpr[ib]), 4),
                          "best_iou_param": float(ps[ii]), "best_pooled_iou": round(float(iou[ii]), 4),
                          "monotonicity_breaks": non_mono})
        fpr, tpr, iou = pooled(counts, "fusion", ds)
        table.append({"subset": diff, "method": "fusion", "default_tpr": round(float(tpr[0]), 4),
                      "default_fpr": round(float(fpr[0]), 4), "default_pooled_iou": round(float(iou[0]), 4),
                      "default_j": round(float(tpr[0] - fpr[0]), 4)})
    out["table"] = table
    return out


def save_curves(counts, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "method", "param", "fpr", "tpr", "pooled_iou"])
        for diff in (*DIFFICULTIES, "All"):
            ds = DIFFICULTIES if diff == "All" else (diff,)
            for m in ("A", "B", "fusion"):
                fpr, tpr, iou = pooled(counts, m, ds)
                for p, x, y, z in zip(params_of(m), fpr, tpr, iou):
                    w.writerow([diff, m, p, round(float(x), 6), round(float(y), 6), round(float(z), 6)])


# ---------------------------------------------------------------- plotting

def _style(ax, title=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.set_xlabel("False positive rate (background pixels marked AO)", color=TEXT2, fontsize=10)
    ax.set_ylabel("True positive rate (AO pixels found)", color=TEXT2, fontsize=10)
    ax.plot([0, 1], [0, 1], ls=(0, (4, 4)), color="#aaaaaa", lw=1)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")


def _draw(ax, counts, ds, annotate=True, legend=True, zoom=False):
    for m in ("A", "B"):
        fpr, tpr, _ = pooled(counts, m, ds)
        ps = params_of(m)
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLOURS[m], lw=2, label=f"{LABELS[m]}, AUC {a:.3f}", zorder=3,
                marker="o" if m == "A" else "s", ms=3)
        d = int(np.flatnonzero(ps == (A_DEFAULT if m == "A" else B_DEFAULT))[0])
        ax.plot(fpr[d], tpr[d], marker="o" if m == "A" else "s", ms=9, color=COLOURS[m],
                mec="white", mew=1.5, zorder=5)
        jb = int(np.argmax(tpr - fpr))
        ax.plot(fpr[jb], tpr[jb], marker="D", ms=8, mfc="white", mec=COLOURS[m], mew=2, zorder=5)
        if annotate:
            name = "t" if m == "A" else "s"
            marks = (0.3, 0.5, 0.7) if m == "A" else (0.8, 1.0, 1.2, 1.5)
            for v in marks:
                i = int(np.flatnonzero(np.isclose(ps, v))[0])
                if zoom and (fpr[i] > 0.4 or tpr[i] < 0.3):
                    continue
                # A runs above-left of B, so A's labels go to the left and B's below-right.
                dx, dy, ha = (-9, 2, "right") if m == "A" else (9, -13, "left")
                ax.annotate(f"{name}={v:g}", (fpr[i], tpr[i]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=8.5, color=TEXT2, ha=ha)
    fpr, tpr, _ = pooled(counts, "fusion", ds)
    ax.plot(fpr, tpr, marker="*", ms=15, color=COLOURS["fusion"], mec="white", mew=1, ls="none",
            zorder=6, label=LABELS["fusion"])
    if annotate:
        ax.annotate("fusion", (fpr[0], tpr[0]), xytext=(9, 3), textcoords="offset points", fontsize=8.5,
                    color=TEXT2)
    if legend:
        from matplotlib.lines import Line2D
        handles, labels = ax.get_legend_handles_labels()
        handles += [Line2D([], [], marker="o", ms=8, color="#888888", mec="white", ls="none"),
                    Line2D([], [], marker="D", ms=7, mfc="white", mec="#888888", mew=2, ls="none")]
        labels += ["default parameter (t = 0.5, s = 1)", "best Youden's J (TPR - FPR)"]
        ax.legend(handles, labels, loc="lower right", fontsize=8.5, frameon=True, framealpha=0.95,
                  edgecolor="#dddddd", labelcolor=TEXT)


def plot(counts, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.4))
    _style(ax1, "Task 1c: pixel ROC on the 355 test images")
    _draw(ax1, counts, DIFFICULTIES, annotate=False)
    _style(ax2, "Zoom: low false-positive region")
    _draw(ax2, counts, DIFFICULTIES, legend=False, zoom=True)
    ax2.set_xlim(0, 0.4)
    ax2.set_ylim(0.3, 1.01)
    ax2.set_aspect("auto")
    fig.text(0.01, 0.01, "Pixels of all images pooled; only the valid (non-padding) region is counted. "
             "Other parameters at their defaults.", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / "roc.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.9))
    for ax, d in zip(axes, DIFFICULTIES):
        _style(ax, d)
        _draw(ax, counts, (d,), annotate=False, legend=False)
        aucs = [auc(*pooled(counts, m, (d,))[:2]) for m in ("A", "B")]
        ax.text(0.97, 0.05, f"AUC   A {aucs[0]:.3f}   B {aucs[1]:.3f}", transform=ax.transAxes, ha="right",
                fontsize=9.5, color=TEXT, bbox=dict(fc="white", ec="#dddddd", boxstyle="round,pad=0.4"))
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [lab.split(", AUC")[0] for lab in labels]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_dir / "roc_by_difficulty.png", dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", help="Path to the extracted Dataset_25 folder.")
    p.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES)
    p.add_argument("--limit", type=int, help="Only the first N images per difficulty (quick test).")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--out", default=str(PROJECT_DIR / "results" / "task1" / "roc"))
    p.add_argument("--plot-only", action="store_true", help="Re-plot from <out>/counts.csv.")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        samples = list_samples(find_dataset(args.dataset), args.difficulty or DIFFICULTIES)
        if args.limit:
            samples = [s for d in DIFFICULTIES for s in [x for x in samples if x.difficulty == d][:args.limit]]
        print(f"ROC on {len(samples)} images, {args.workers} workers")
        save_counts(collect(samples, args.workers), out / "counts.csv")
    counts = load_counts(out / "counts.csv")
    save_curves(counts, out / "curves.csv")
    summary = summarise(counts)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(counts, out)
    for r in summary["table"]:
        if r["subset"] == "All" or len(counts["A"]) == 1:
            print(json.dumps(r))
    print(f"wrote {out}/roc.png, roc_by_difficulty.png, summary.json, curves.csv, counts.csv")


if __name__ == "__main__":
    main()
