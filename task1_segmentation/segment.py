"""Run a Task 1 method on arbitrary images or video frames (e.g. our own footage).

Examples (from the project folder):
    .venv/bin/python -m task1_segmentation.segment --method a_kmeans photo1.jpg photo2.jpg
    .venv/bin/python -m task1_segmentation.segment --method a_kmeans --video clip.mp4 --times 60 454
    .venv/bin/python -m task1_segmentation.segment --method a_kmeans photo.jpg --gt photo_mask.png
    .venv/bin/python -m task1_segmentation.segment --method fusion photo.jpg --params '{"cov_power": 1.5}'

For each input it writes <name>_mask.png (0/255) and <name>_overlay.png (red = prediction,
green = ground truth if given) to results/task1/<method>/custom/ unless --out is set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .data import load_image, load_mask
from .methods import get_method
from .metrics import confusion
from .viz import overlay, save_rgb

PROJECT_DIR = Path(__file__).resolve().parent.parent


def video_frame(path: str, seconds: float) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read frame at {seconds}s from {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", help="Image files.")
    p.add_argument("--method", required=True)
    p.add_argument("--video", help="Video file to take frames from.")
    p.add_argument("--times", nargs="+", type=float, default=[], help="Frame times in seconds for --video.")
    p.add_argument("--gt", help="Ground-truth mask for a single input image.")
    p.add_argument("--params", default="{}", help='Keyword arguments for the method as JSON, e.g. \'{"b_scale": 1.02}\'.')
    p.add_argument("--out", help="Output folder.")
    args = p.parse_args(argv)

    inputs = [(Path(f).stem, load_image(f)) for f in args.images]
    if args.video:
        inputs += [(f"{Path(args.video).stem}_t{t:g}s", video_frame(args.video, t)) for t in args.times]
    if not inputs:
        p.error("give image files and/or --video with --times")
    if args.gt and len(inputs) != 1:
        p.error("--gt needs exactly one input")

    method, params = get_method(args.method), json.loads(args.params)
    out = Path(args.out or PROJECT_DIR / "results" / "task1" / args.method / "custom")
    out.mkdir(parents=True, exist_ok=True)
    for name, image in inputs:
        result = method(image, **params)
        gt = load_mask(args.gt) if args.gt else None
        cv2.imwrite(str(out / f"{name}_mask.png"), result.mask.astype(np.uint8) * 255)
        save_rgb(out / f"{name}_overlay.png", overlay(image, result.mask, gt))
        line = f"{name}: AO area {100 * result.mask.mean():.1f}% of image"
        if gt is not None:
            c = confusion(result.mask, gt)
            line += f", IoU {c.iou:.3f}, TPR {c.tpr:.3f}, FPR {c.fpr:.4f}"
        print(line)
        (out / f"{name}_info.json").write_text(json.dumps(result.info, indent=2) + "\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
