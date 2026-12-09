"""Evaluate a Task 1 method on Dataset_25.

Examples (run from the project folder, i.e. ComputerVisionSensing-Globe-Detection-Project/):
    .venv/bin/python -m task1_segmentation.evaluate --selftest
    .venv/bin/python -m task1_segmentation.evaluate --method all_valid
    .venv/bin/python -m task1_segmentation.evaluate --method all_valid --keys Easy/000016 Hard/000016 --save-overlays

Outputs go to results/task1/<method>/: per_image.csv, summary.json and, optionally, overlays/.
Summary reports both the per-image mean IoU (each image counts equally) and the pooled IoU
(all pixels counted together, so large AOs dominate), split by difficulty.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from .data import DIFFICULTIES, find_dataset, list_samples, load_image, load_mask
from .methods import get_method
from .metrics import Confusion, RocAccumulator, confusion
from .valid_region import padding_mask
from .viz import overlay, save_rgb

PROJECT_DIR = Path(__file__).resolve().parent.parent


def summarise(rows: list[dict]) -> dict:
    out = {}
    for group in (*DIFFICULTIES, "ALL"):
        sel = [r for r in rows if group == "ALL" or r["difficulty"] == group]
        if not sel:
            continue
        pooled = sum((r["_conf"] for r in sel), Confusion())
        iou = np.array([r["iou"] for r in sel])
        out[group] = {
            "n": len(sel),
            "mean_iou": float(np.nanmean(iou)),
            "median_iou": float(np.nanmedian(iou)),
            "min_iou": float(np.nanmin(iou)),
            "pooled_iou": pooled.iou,
            "mean_tpr": float(np.nanmean([r["tpr"] for r in sel])),
            "mean_fpr": float(np.nanmean([r["fpr"] for r in sel])),
            "mean_seconds": float(np.mean([r["seconds"] for r in sel])),
        }
    return out


def print_summary(summary: dict) -> None:
    print(f"{'subset':7s} {'n':>4s} {'meanIoU':>8s} {'median':>7s} {'min':>6s} {'pooledIoU':>9s} "
          f"{'TPR':>6s} {'FPR':>6s} {'s/img':>6s}")
    for g, s in summary.items():
        print(f"{g:7s} {s['n']:4d} {s['mean_iou']:8.3f} {s['median_iou']:7.3f} {s['min_iou']:6.3f} "
              f"{s['pooled_iou']:9.3f} {s['mean_tpr']:6.3f} {s['mean_fpr']:6.3f} {s['mean_seconds']:6.2f}")


def run(args) -> None:
    root = find_dataset(args.dataset)
    samples = list_samples(root, args.difficulty or DIFFICULTIES)
    if args.keys:
        wanted = set(args.keys)
        samples = [s for s in samples if s.key in wanted]
        missing = wanted - {s.key for s in samples}
        if missing:
            raise SystemExit(f"Unknown keys: {sorted(missing)}")
    if args.limit:
        samples = samples[: args.limit]

    method = get_method(args.method)
    out_dir = Path(args.out or PROJECT_DIR / "results" / "task1" / args.method)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        (out_dir / "overlays").mkdir(exist_ok=True)

    rows = []
    for i, s in enumerate(samples, 1):
        image, gt = load_image(s.image_path), load_mask(s.mask_path)
        t0 = time.perf_counter()
        result = method(image)
        seconds = time.perf_counter() - t0
        c = confusion(result.mask, gt)
        rows.append({"key": s.key, "difficulty": s.difficulty, "iou": c.iou, "dice": c.dice,
                     "tpr": c.tpr, "fpr": c.fpr, "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
                     "seconds": seconds, "_conf": c})
        if args.save_overlays:
            save_rgb(out_dir / "overlays" / f"{s.difficulty}_{s.stem}.png", overlay(image, result.mask, gt))
        if args.verbose or len(samples) <= 10:
            print(f"[{i}/{len(samples)}] {s.key}  IoU={c.iou:.3f}  TPR={c.tpr:.3f}  FPR={c.fpr:.4f}  {seconds:.2f}s")
        elif i % 50 == 0:
            print(f"  {i}/{len(samples)} images", file=sys.stderr)

    fields = [k for k in rows[0] if not k.startswith("_")]
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    (out_dir / "summary.json").write_text(json.dumps({"method": args.method, "dataset": str(root),
                                                      "subsets": summary}, indent=2) + "\n")
    print_summary(summary)
    print(f"Saved results to {out_dir}")


def selftest(args) -> None:
    """Check the metric code on known cases and the padding detector against the ground truth."""
    root = find_dataset(args.dataset)
    samples = list_samples(root)
    gt = load_mask(samples[0].mask_path)
    assert confusion(gt, gt).iou == 1.0 and confusion(gt, gt).fpr == 0.0
    empty = confusion(np.zeros_like(gt), gt)
    assert empty.iou == 0.0 and empty.tpr == 0.0 and empty.fpr == 0.0
    roc = RocAccumulator([0.25, 0.5, 0.75])
    roc.update(gt.astype(float), gt)
    fpr, tpr = roc.curve()
    assert np.allclose(tpr, 1) and np.allclose(fpr, 0), (fpr, tpr)
    print("metrics: OK")

    # The ground truth is clipped at the padding, so almost no AO pixel should lie inside it.
    leaked, total, with_pad = 0, 0, 0
    for s in samples:
        pad = padding_mask(load_image(s.image_path))
        g = load_mask(s.mask_path)
        leaked += int((pad & g).sum())
        total += int(g.sum())
        with_pad += bool(pad.any())
    print(f"padding detector: {with_pad}/{len(samples)} images contain padding; "
          f"AO pixels inside detected padding = {leaked} of {total} ({100 * leaked / total:.4f}%)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", help="Method name (see task1_segmentation/methods/__init__.py).")
    p.add_argument("--dataset", help="Path to the extracted Dataset_25 folder.")
    p.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES)
    p.add_argument("--keys", nargs="+", help="Only these images, e.g. Easy/000016 Hard/000016.")
    p.add_argument("--limit", type=int, help="Only the first N selected images.")
    p.add_argument("--out", help="Output folder (default: results/task1/<method>).")
    p.add_argument("--save-overlays", action="store_true", help="Save prediction/ground-truth overlays.")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args(argv)
    if args.selftest:
        selftest(args)
    elif args.method:
        run(args)
    else:
        p.error("give --method NAME or --selftest")


if __name__ == "__main__":
    main()
