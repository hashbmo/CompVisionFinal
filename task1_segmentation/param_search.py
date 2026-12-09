"""Task 1d: parameter search for the fusion method, as two heatmaps.

Grid (a), as the brief asks ("based on your parameter choices in 1c"): a_threshold x b_scale,
  the two parameters varied for the ROC curves of A and B.
Grid (b), the fusion's own weights: cov_power x vis_power. The fusion picks the candidate with the
  largest F x coverage^cov_power x visibility^vis_power; raising the whole score to any positive
  power does not change the pick, so with F's exponent fixed at 1 these two exponents are the only
  free choice in how edge and visibility evidence are weighed against colour evidence.

Metric: mean per-image IoU (primary). Youden's J (pooled pixels, valid region, as in 1c) and the
number of failures (IoU < 0.5) are reported too.

Selection rule (fixed before looking at the results): on the tuning split take every cell whose
mean IoU is within EPS of the best, and among those pick the cell whose worst drop to any of its
8 neighbours is smallest, i.e. the most stable point of the plateau rather than a lucky peak.

Splits: tuning 75% / hold-out 25% (data.split_tune_holdout: stratified by difficulty, identical
images kept together, seed 0). Heatmaps and selection use the tuning split; the chosen point and
the 1b default are compared on the hold-out split image by image (bootstrap 95% interval of the
mean difference). A 4-fold cross-validation checks whether the choice is stable across splits.
Note: the 1b defaults were chosen during development on all 355 images, so the hold-out split is
new data only for the 1d choice, which makes the comparison favour the defaults if anything.

How it is computed (each image once per grid, all cells from that):
  (a) for each a_threshold run the fusion once; b_scale only rescales the chosen ellipse, so all
      scales come from its score map (1 - rho), exactly as in 1c.
  (b) run fusion_candidates once (nothing in it depends on the weights), record every candidate's
      F, precision, coverage, visibility and its TP / FP against the ground truth, then replay
      fusion.decide for every weight pair. Both grids must reproduce the default fusion exactly.

Usage (from the project folder):
    python -m task1_segmentation.param_search             # both grids, ~12 min on 8 cores
    python -m task1_segmentation.param_search --grid b    # only grid b, ~1 min
    python -m task1_segmentation.param_search --plot-only # re-analyse and re-plot saved counts
Output: results/task1/param_search/
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .data import (DIFFICULTIES, find_dataset, image_hash, list_samples, load_image, load_mask,  # noqa: E402
                   split_tune_holdout)
from .methods.b_hough import render, to_full_res  # noqa: E402
from .methods.fusion import Candidate, Outline, decide, fusion, fusion_candidates  # noqa: E402
from .valid_region import valid_mask  # noqa: E402
from .viz import overlay  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent

GRIDS = {
    "a": {"x": ("b_scale", np.round(np.r_[0.80, 0.85, np.linspace(0.90, 1.10, 21), 1.15, 1.20], 2)),
          "y": ("a_threshold", np.round(np.linspace(0.20, 0.80, 13), 2)),
          "default": {"a_threshold": 0.5, "b_scale": 1.0}},
    "b": {"x": ("cov_power", np.round(np.linspace(0.0, 4.0, 17), 2)),
          "y": ("vis_power", np.round(np.linspace(0.0, 3.0, 13), 2)),
          "default": {"cov_power": 2.0, "vis_power": 1.0}},
}
EPS = 0.005          # "as good as the best": within half an IoU percentage point
N_BOOT = 2000
OWN_FRAMES = [("G12_Spinning.mp4", 60.0), ("G12_Spinning.mp4", 454.0), ("G8_Spinning_Diff_Angle.mp4", 300.0)]
TEXT, TEXT2 = "#191919", "#666666"


# ---------------------------------------------------------------- per-image work (workers)

def _counts(mask_valid, g):
    return int(np.count_nonzero(mask_valid & g)), int(np.count_nonzero(mask_valid & ~g))


def _work_a(job):
    """TP / FP for every (a_threshold, b_scale) cell of one image -> arrays [n_y, n_x]."""
    cv2.setNumThreads(1)
    key, image_path, mask_path = job
    image, gt = load_image(image_path), load_mask(mask_path)
    valid = valid_mask(image)
    g = gt[valid]
    scales, thresholds = GRIDS["a"]["x"][1], GRIDS["a"]["y"][1]
    tp = np.zeros((len(thresholds), len(scales)), np.int64)
    fp = np.zeros_like(tp)
    for iy, t in enumerate(thresholds):
        res = fusion(image, a_threshold=float(t))
        if res.info["decision"] == "shape":
            rho = 1.0 - res.score[valid].astype(np.float64)
            tp[iy] = np.searchsorted(np.sort(rho[g]), scales, side="right")
            fp[iy] = np.searchsorted(np.sort(rho[~g]), scales, side="right")
        else:  # fallback to A's mask: the scale does not apply
            tp[iy], fp[iy] = _counts(res.mask[valid], g)
    return key, tp, fp, int(g.sum()), int((~g).sum())


def _work_b(job):
    """Every candidate's evidence and its TP / FP, so any weight pair can be replayed."""
    cv2.setNumThreads(1)
    key, image_path, mask_path = job
    image, gt = load_image(image_path), load_mask(mask_path)
    valid = valid_mask(image)
    g = gt[valid]
    ev = fusion_candidates(image)

    def rec(o):
        m, _ = render(ev.ctx.full_shape, to_full_res(ev.ctx, o.ellipse), ev.ctx.valid_full, 1.0)
        tp, fp = _counts(m[valid], g)
        return {"kind": o.kind, "f": o.f, "prec": o.prec, "cov": o.cov, "vis": o.vis, "tp": tp, "fp": fp}

    cands = [{"source": c.source, "plain": rec(c.plain), "refined": rec(c.refined)} for c in ev.candidates]
    a_tp, a_fp = _counts(ev.res_a.mask[valid], g)
    return {"key": key, "colour_found": ev.colour_found, "cands": cands, "a_tp": a_tp, "a_fp": a_fp,
            "n_pos": int(g.sum()), "n_neg": int((~g).sum())}


def _run(fn, samples, workers, label):
    jobs = [(s.key, s.image_path, s.mask_path) for s in samples]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for n, r in enumerate(pool.map(fn, jobs, chunksize=1), 1):
            out.append(r)
            if n % 50 == 0 or n == len(jobs):
                print(f"  grid {label}: {n}/{len(jobs)} images, {time.time() - t0:.0f}s", flush=True)
    return out


def replay_b(records):
    """TP / FP of fusion.decide for every (vis_power, cov_power) cell -> arrays [n_img, n_y, n_x]."""
    alphas, betas = GRIDS["b"]["x"][1], GRIDS["b"]["y"][1]
    tp = np.zeros((len(records), len(betas), len(alphas)), np.int64)
    fp = np.zeros_like(tp)
    for n, r in enumerate(records):
        cands = [Candidate(c["source"], Outline(None, c["plain"]["kind"], *(c["plain"][k] for k in ("f", "prec", "cov", "vis"))),
                           Outline(None, c["refined"]["kind"], *(c["refined"][k] for k in ("f", "prec", "cov", "vis"))))
                 for c in r["cands"]]
        for iy, b in enumerate(betas):
            for ix, a in enumerate(alphas):
                decision, i, o, _ = decide(cands, r["colour_found"], cov_power=float(a), vis_power=float(b))
                if decision == "shape":
                    c = r["cands"][i]["plain" if o is cands[i].plain else "refined"]
                    tp[n, iy, ix], fp[n, iy, ix] = c["tp"], c["fp"]
                else:
                    tp[n, iy, ix], fp[n, iy, ix] = r["a_tp"], r["a_fp"]
    return tp, fp


# ---------------------------------------------------------------- analysis

def iou_of(tp, fp, n_pos):
    """Per-image IoU = TP / (TP + FP + FN) = TP / (n_pos + FP)."""
    n_pos = n_pos.reshape((-1,) + (1,) * (tp.ndim - 1))
    return tp / np.maximum(n_pos + fp, 1)


def pooled_j(tp, fp, n_pos, n_neg, idx):
    return tp[idx].sum(0) / n_pos[idx].sum() - fp[idx].sum(0) / n_neg[idx].sum()


def pick(M, eps=EPS):
    """Most stable cell of the near-best plateau: among cells within eps of the maximum, the one
    whose largest drop to an 8-neighbour is smallest (ties: higher value). Returns (iy, ix)."""
    near = M >= M.max() - eps
    pad = np.pad(M, 1, constant_values=np.nan)
    H, W = M.shape
    drops = [M - pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    worst = np.nanmax(np.stack(drops), axis=0)
    worst = np.where(near, worst, np.inf)
    cand = np.flatnonzero(worst.ravel() == worst.min())
    best = cand[np.argmax(M.ravel()[cand])]
    return np.unravel_index(best, M.shape)


def folds(samples, k=4, seed=0):
    """k stratified folds with identical images kept together. Returns a fold index per sample."""
    rng = random.Random(seed)
    fold_of = {}
    for d in DIFFICULTIES:
        groups = defaultdict(list)
        for s in samples:
            if s.difficulty == d:
                groups[image_hash(s)].append(s.key)
        keys = sorted(groups)
        rng.shuffle(keys)
        size = [0] * k
        for h in keys:
            f = int(np.argmin(size))
            for key in groups[h]:
                fold_of[key] = f
            size[f] += len(groups[h])
    return np.array([fold_of[s.key] for s in samples])


def analyse(name, tp, fp, n_pos, n_neg, keys, difficulty, tune, hold, fold):
    xs_name, xs = GRIDS[name]["x"]
    ys_name, ys = GRIDS[name]["y"]
    dflt = GRIDS[name]["default"]
    d_idx = (int(np.flatnonzero(ys == dflt[ys_name])[0]), int(np.flatnonzero(xs == dflt[xs_name])[0]))
    iou = iou_of(tp, fp, n_pos)                      # [n_img, n_y, n_x]
    M = iou[tune].mean(0)
    iy, ix = pick(M)
    chosen = {ys_name: float(ys[iy]), xs_name: float(xs[ix])}

    d_hold, c_hold = iou[hold, d_idx[0], d_idx[1]], iou[hold, iy, ix]
    diff = c_hold - d_hold
    rng = np.random.default_rng(0)
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)])

    cv_choice, cv_iou, cv_def = [], np.zeros(len(keys)), np.zeros(len(keys))
    for f in range(fold.max() + 1):
        tr, te = fold != f, fold == f
        fy, fx = pick(iou[tr].mean(0))
        cv_choice.append({ys_name: float(ys[fy]), xs_name: float(xs[fx])})
        cv_iou[te], cv_def[te] = iou[te, fy, fx], iou[te, d_idx[0], d_idx[1]]

    def stats(idx, cell):
        v = iou[idx, cell[0], cell[1]]
        return {"mean_iou": round(float(v.mean()), 4), "failures": int((v < 0.5).sum()),
                "pooled_j": round(float(pooled_j(tp[:, cell[0], cell[1]], fp[:, cell[0], cell[1]], n_pos, n_neg, idx)), 4),
                **{f"mean_iou_{d}": round(float(v[difficulty[idx] == d].mean()), 4) for d in DIFFICULTIES}}

    return {
        "grid": name, "x": xs_name, "y": ys_name, "default": dflt, "chosen": chosen,
        "cell_default": d_idx, "cell_chosen": (int(iy), int(ix)),
        "tune": {"n": int(tune.sum()), "best_cell_mean_iou": round(float(M.max()), 4),
                 "default": stats(tune, d_idx), "chosen": stats(tune, (iy, ix)),
                 "cells_within_eps": int((M >= M.max() - EPS).sum())},
        "holdout": {"n": int(hold.sum()), "default": stats(hold, d_idx), "chosen": stats(hold, (iy, ix)),
                    "mean_diff": round(float(diff.mean()), 4),
                    "diff_ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
                    "better": int((diff > 0.01).sum()), "worse": int((diff < -0.01).sum()),
                    "same": int((np.abs(diff) <= 0.01).sum()),
                    "largest_changes": [(keys[i], round(float(d_hold[j]), 3), round(float(c_hold[j]), 3))
                                        for j, i in sorted(enumerate(np.flatnonzero(hold)),
                                                           key=lambda t: -abs(diff[t[0]]))[:5]]},
        "cv4": {"choices": cv_choice, "mean_iou_chosen": round(float(cv_iou.mean()), 4),
                "mean_iou_default": round(float(cv_def.mean()), 4)},
        "_M": M, "_iou": iou,
    }


# ---------------------------------------------------------------- plots

def _heat(ax, fig, M, res, title, cbar_label, fmt="{:.3f}", cmap="Blues", lower_better=False):
    xs_name, xs = GRIDS[res["grid"]]["x"]
    ys_name, ys = GRIDS[res["grid"]]["y"]
    im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap + ("_r" if lower_better else ""),
                   interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, color=TEXT2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    step_x = 1 if len(xs) <= 17 else 2
    ax.set_xticks(range(0, len(xs), step_x))
    ax.set_xticklabels([f"{v:g}" for v in xs[::step_x]], fontsize=8, color=TEXT2, rotation=0)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([f"{v:g}" for v in ys], fontsize=8, color=TEXT2)
    ax.set_xlabel(xs_name, color=TEXT2, fontsize=10)
    ax.set_ylabel(ys_name, color=TEXT2, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    dy, dx = res["cell_default"]
    cy, cx = res["cell_chosen"]
    ax.plot(dx, dy, marker="o", ms=11, mfc="none", mec="white", mew=3.5)
    ax.plot(dx, dy, marker="o", ms=11, mfc="none", mec=TEXT, mew=1.6)
    ax.plot(cx, cy, marker="*", ms=15, color=TEXT, mec="white", mew=1.2)
    ax.annotate(f"1b default {fmt.format(M[dy, dx])}", (dx, dy), xytext=(8, -14), textcoords="offset points",
                fontsize=8.5, color=TEXT, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.annotate(f"1d choice {fmt.format(M[cy, cx])}", (cx, cy), xytext=(8, 7), textcoords="offset points",
                fontsize=8.5, color=TEXT, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))


def plot(results, data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in ("a", "b") if n in results]
    # Main figure: mean IoU on the tuning split.
    fig, axes = plt.subplots(1, len(names), figsize=(7.2 * len(names), 5.6), squeeze=False)
    titles = {"a": "(a) 1c parameters: A threshold x B outline scale",
              "b": "(b) fusion weights: edge (cov) and visibility exponents"}
    for ax, n in zip(axes[0], names):
        _heat(ax, fig, results[n]["_M"], results[n], titles[n], "mean IoU (tuning split)")
    fig.text(0.01, 0.01, f"Tuning split ({results[names[0]]['tune']['n']} images). Circle = 1b default, "
             f"star = 1d choice (most stable cell within {EPS} of the best).", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "param_search.png", dpi=200)
    plt.close(fig)

    # Secondary metrics: pooled Youden's J and number of failures.
    fig, axes = plt.subplots(2, len(names), figsize=(7.2 * len(names), 10), squeeze=False)
    for col, n in enumerate(names):
        tp, fp, n_pos, n_neg, tune = data[n]["tp"], data[n]["fp"], data["n_pos"], data["n_neg"], data["tune"]
        J = pooled_j(tp, fp, n_pos, n_neg, tune)
        F = (results[n]["_iou"][tune] < 0.5).sum(0).astype(float)
        _heat(axes[0, col], fig, J, results[n], f"({n}) pooled Youden's J", "J = TPR - FPR (tuning split)")
        _heat(axes[1, col], fig, F, results[n], f"({n}) failures", "images with IoU < 0.5 (tuning split)",
              fmt="{:.0f}", cmap="Oranges")
    fig.tight_layout()
    fig.savefig(out / "param_search_j_failures.png", dpi=170)
    plt.close(fig)

    # Details: 1-D profiles of grid (a), and the per-image change on the hold-out split.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    if "a" in results:
        iou, tune, diff_ = results["a"]["_iou"], data["tune"], data["difficulty"]
        ys, xs = GRIDS["a"]["y"][1], GRIDS["a"]["x"][1]
        ix1 = int(np.flatnonzero(xs == 1.0)[0])
        iy5 = int(np.flatnonzero(ys == 0.5)[0])
        styles = {"All": ("#191919", "-"), "Easy": ("#257de0", "--"), "Medium": ("#f47230", "-."), "Hard": ("#00b894", ":")}
        for lab, (c, ls) in styles.items():
            sel = tune if lab == "All" else tune & (diff_ == lab)
            axes[0].plot(ys, iou[sel][:, :, ix1].mean(0), color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
            axes[1].plot(xs, iou[sel][:, iy5, :].mean(0), color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
        axes[0].set(xlabel="a_threshold (b_scale = 1)", ylabel="mean IoU (tuning split)")
        axes[1].set(xlabel="b_scale (a_threshold = 0.5)", ylabel="mean IoU (tuning split)")
        axes[0].set_title("(a) profile along a_threshold", loc="left", fontsize=10.5, color=TEXT)
        axes[1].set_title("(a) profile along b_scale", loc="left", fontsize=10.5, color=TEXT)
        axes[0].legend(fontsize=8.5, frameon=False, ncol=4, loc="center", bbox_to_anchor=(0.5, 0.74))
    for n, c in (("a", "#257de0"), ("b", "#f47230")):
        if n not in results:
            continue
        r, iou = results[n], results[n]["_iou"]
        hold = data["hold"]
        d = iou[hold, r["cell_chosen"][0], r["cell_chosen"][1]] - iou[hold, r["cell_default"][0], r["cell_default"][1]]
        axes[2].hist(d, bins=np.linspace(-1, 1, 41), color=c, alpha=0.6, label=f"grid ({n}): {r['holdout']['better']} better, "
                     f"{r['holdout']['worse']} worse")
    axes[2].set(xlabel="IoU(1d choice) - IoU(1b default), per hold-out image", ylabel="images", yscale="log")
    axes[2].set_title("Per-image change on the hold-out split", loc="left", fontsize=10.5, color=TEXT)
    axes[2].legend(fontsize=8.5, frameon=False)
    for ax in axes:
        ax.grid(color="#e6e6e6")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "param_search_details.png", dpi=170)
    plt.close(fig)


def compare_images(results, samples_by_key, out, video_dir):
    """Side-by-side masks of the 1b default and the 1d choice: the hold-out test image that changes
    most, and our own frames (no ground truth)."""
    params = {n: (results[n]["default"], results[n]["chosen"]) for n in results}
    rows = []
    for n, (dflt, chosen) in params.items():
        key = results[n]["holdout"]["largest_changes"][0][0]
        s = samples_by_key[key]
        image, gt = load_image(s.image_path), load_mask(s.mask_path)
        panels = []
        for label, p in (("1b default", dflt), ("1d choice", chosen)):
            res = fusion(image, **p)
            v = overlay(image, res.mask, gt)
            inter = np.count_nonzero(res.mask & gt)
            iou = inter / max(np.count_nonzero(res.mask | gt), 1)
            _label(v, f"grid ({n}) {key} {label} {json.dumps(p)}  IoU {iou:.2f}")
            panels.append(v)
        cv2.imwrite(str(out / f"compare_{n}_{key.replace('/', '_')}.jpg"),
                    cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append(key)

    own = []
    for video, t in OWN_FRAMES:
        path = video_dir / video
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            continue
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        name = f"{Path(video).stem}_t{t:g}s"
        masks = {"default": fusion(image)}
        panels = [_label(overlay(image, masks["default"].mask), f"{name} 1b default")]
        changed = {}
        for n, (_, chosen) in params.items():
            m = fusion(image, **chosen)
            panels.append(_label(overlay(image, m.mask), f"{name} grid ({n}) 1d choice {json.dumps(chosen)}"))
            changed[n] = round(float(np.mean(m.mask != masks["default"].mask)) * 100, 3)
        small = [cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for p in panels]
        cv2.imwrite(str(out / f"compare_own_{name}.jpg"), cv2.cvtColor(np.hstack(small), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        own.append({"frame": name, "pixels_changed_percent": changed})
    return rows, own


def _label(img, text):
    scale = img.shape[1] / 1280
    cv2.rectangle(img, (0, 0), (img.shape[1], int(46 * scale)), (0, 0, 0), -1)
    cv2.putText(img, text, (int(10 * scale), int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                (255, 255, 255), max(1, int(2 * scale)))
    return img


# ---------------------------------------------------------------- main

def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", help="Path to the extracted Dataset_25 folder.")
    p.add_argument("--grid", choices=("a", "b", "both"), default="both")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--out", default=str(PROJECT_DIR / "results" / "task1" / "param_search"))
    p.add_argument("--videos", default=str(PROJECT_DIR.parent / "Videos _And_Photos" / "Rotation Videos"),
                   help="Folder with our own videos (for the own-image comparison).")
    p.add_argument("--plot-only", action="store_true", help="Re-analyse and re-plot the saved counts.")
    p.add_argument("--no-images", action="store_true", help="Skip the comparison images.")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = list_samples(find_dataset(args.dataset))
    keys = [s.key for s in samples]
    names = ["a", "b"] if args.grid == "both" else [args.grid]

    if not args.plot_only:
        if "b" in names:
            recs = _run(_work_b, samples, args.workers, "b")
            (out / "grid_b_candidates.json").write_text(json.dumps(recs))
        if "a" in names:
            ra = _run(_work_a, samples, args.workers, "a")
            np.savez_compressed(out / "grid_a_counts.npz", keys=np.array([r[0] for r in ra]),
                                tp=np.stack([r[1] for r in ra]), fp=np.stack([r[2] for r in ra]),
                                n_pos=np.array([r[3] for r in ra]), n_neg=np.array([r[4] for r in ra]))

    data = {"difficulty": np.array([s.difficulty for s in samples])}
    tune_s, hold_s = split_tune_holdout(samples)
    tune_keys, hold_keys = {s.key for s in tune_s}, {s.key for s in hold_s}
    data["tune"] = np.array([k in tune_keys for k in keys])
    data["hold"] = np.array([k in hold_keys for k in keys])
    fold = folds(samples)
    for n in ("a", "b"):
        if n == "a" and (out / "grid_a_counts.npz").exists():
            z = np.load(out / "grid_a_counts.npz")
            order = {k: i for i, k in enumerate(z["keys"].tolist())}
            idx = [order[k] for k in keys]
            data["a"] = {"tp": z["tp"][idx], "fp": z["fp"][idx]}
            data["n_pos"], data["n_neg"] = z["n_pos"][idx], z["n_neg"][idx]
        if n == "b" and (out / "grid_b_candidates.json").exists():
            recs = {r["key"]: r for r in json.loads((out / "grid_b_candidates.json").read_text())}
            recs = [recs[k] for k in keys]
            tp, fp = replay_b(recs)
            data["b"] = {"tp": tp, "fp": fp}
            data["n_pos"] = np.array([r["n_pos"] for r in recs])
            data["n_neg"] = np.array([r["n_neg"] for r in recs])

    results = {}
    for n in ("a", "b"):
        if n in data:
            results[n] = analyse(n, data[n]["tp"], data[n]["fp"], data["n_pos"], data["n_neg"], keys,
                                 data["difficulty"], data["tune"], data["hold"], fold)
    # Consistency: both grids at their defaults are the same configuration of the fusion.
    if "a" in results and "b" in results:
        ia = results["a"]["_iou"][:, results["a"]["cell_default"][0], results["a"]["cell_default"][1]]
        ib = results["b"]["_iou"][:, results["b"]["cell_default"][0], results["b"]["cell_default"][1]]
        assert np.allclose(ia, ib), "grid a and grid b disagree at the default parameters"
        print(f"check: both grids reproduce the default fusion, mean IoU {ia.mean():.4f} on all 355 images")

    plot(results, data, out)
    if not args.no_images:
        rows, own = compare_images(results, {s.key: s for s in samples}, out, Path(args.videos))
        for n, key in zip(results, rows):
            results[n]["compare_image"] = key
        for n in results:
            results[n]["own_frames_pixels_changed_percent"] = {o["frame"]: o["pixels_changed_percent"].get(n) for o in own}
    summary = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in results.items()}
    summary["settings"] = {"eps": EPS, "bootstrap": N_BOOT, "split": "split_tune_holdout(seed=0)",
                           "grids": {n: {"x": [GRIDS[n]["x"][0], GRIDS[n]["x"][1].tolist()],
                                         "y": [GRIDS[n]["y"][0], GRIDS[n]["y"][1].tolist()]} for n in GRIDS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for n, r in summary.items():
        if n != "settings":
            print(json.dumps({k: r[k] for k in ("grid", "chosen", "tune", "holdout", "cv4")}, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
