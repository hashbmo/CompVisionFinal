"""Task 2a: geometric centre of the AO in images.

Two estimators per image (see common.measure_frame):
  centroid : image moments of the binary mask
  ellipse  : centre of the outline fitted by Task 1 fusion (robust to occlusion / frame clipping)
  arc      : circle fitted to the visible outline points that are not on the frame border (robust when the AO is
             cut off by the frame); best_centre() uses the ellipse only if it agrees with this, else the arc

Examples (from the project folder):
    python -m task2_measurement.a_centre photo1.jpg photo2.jpg
    python -m task2_measurement.a_centre --dataset-eval --difficulty Easy Medium Hard --limit 60
Outputs: results/task2/centre/ (overlays, centres.csv or dataset_eval.csv + summary printed).
"""
from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from task1_segmentation.data import DIFFICULTIES, find_dataset, list_samples, load_image, load_mask

from .common import DEFAULT_METHOD, RESULTS, best_centre, draw_centres, measure_frame, save_rgb

OUT = RESULTS / "centre"


def mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] else (np.nan, np.nan)


def run_images(paths: list[str], method: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        img = load_image(p)
        m = measure_frame(img, method)
        cx, cy, src = best_centre(m)
        name = p.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        save_rgb(OUT / f"{name}_centres.png", draw_centres(img, m))
        rows.append({"image": name, "decision": m["decision"], "centre_used": src, "cx": cx, "cy": cy,
                     "centroid_x": m["centroid_x"], "centroid_y": m["centroid_y"],
                     "ellipse_x": m["ellipse_x"], "ellipse_y": m["ellipse_y"],
                     "arc_x": m["arc_x"], "arc_y": m["arc_y"], "arc_r": m["arc_r"]})
        print(f"{name}: {src} centre ({cx:.1f}, {cy:.1f}); centroid ({m['centroid_x']:.1f}, {m['centroid_y']:.1f}); "
              f"arc-fit ({m['arc_x']:.1f}, {m['arc_y']:.1f}, r={m['arc_r']:.1f}); decision={m['decision']}")
    with open(OUT / "centres.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved to {OUT}")


def run_dataset(difficulties, limit, method, dataset) -> None:
    """Compare predicted centres with the centroid of the ground-truth mask (pixel error, per difficulty)."""
    OUT.mkdir(parents=True, exist_ok=True)
    samples = list_samples(find_dataset(dataset), difficulties)
    if limit:
        samples = samples[::max(1, len(samples) // limit)][:limit]  # evenly spread, not just the first images
    rows = []
    for s in samples:
        img, gt = load_image(s.image_path), load_mask(s.mask_path)
        gx, gy = mask_centroid(gt)
        m = measure_frame(img, method)
        diag = float(np.hypot(*gt.shape))
        r = {"key": s.key, "difficulty": s.difficulty, "decision": m["decision"], "gt_x": gx, "gt_y": gy,
             "centroid_err_px": float(np.hypot(m["centroid_x"] - gx, m["centroid_y"] - gy)),
             "ellipse_err_px": float(np.hypot(m["ellipse_x"] - gx, m["ellipse_y"] - gy)),
             "diag_px": diag}
        rows.append(r)
        print(f"{s.key}: centroid err {r['centroid_err_px']:.1f}px, ellipse err {r['ellipse_err_px']:.1f}px ({m['decision']})")
    with open(OUT / "dataset_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nMedian / mean error in pixels (ellipse error only where the shape branch won):")
    for d in (*difficulties, "ALL"):
        sel = [r for r in rows if d == "ALL" or r["difficulty"] == d]
        if not sel:
            continue
        c = np.array([r["centroid_err_px"] for r in sel])
        e = np.array([r["ellipse_err_px"] for r in sel])
        e = e[np.isfinite(e)]
        print(f"  {d:6s} n={len(sel):3d}  centroid {np.median(c):6.1f} / {np.mean(c):6.1f}   "
              f"ellipse {np.median(e) if len(e) else float('nan'):6.1f} / {np.mean(e) if len(e) else float('nan'):6.1f} (n={len(e)})")
    print(f"Saved to {OUT / 'dataset_eval.csv'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*")
    p.add_argument("--method", default=DEFAULT_METHOD)
    p.add_argument("--dataset-eval", action="store_true", help="Compare with ground-truth centroids on Dataset_25.")
    p.add_argument("--difficulty", nargs="+", default=list(DIFFICULTIES), choices=DIFFICULTIES)
    p.add_argument("--limit", type=int, default=0, help="Evaluate about this many images (0 = all).")
    p.add_argument("--dataset")
    a = p.parse_args(argv)
    if a.dataset_eval:
        run_dataset(a.difficulty, a.limit, a.method, a.dataset)
    elif a.images:
        run_images(a.images, a.method)
    else:
        p.error("give image files or --dataset-eval")


if __name__ == "__main__":
    main()
