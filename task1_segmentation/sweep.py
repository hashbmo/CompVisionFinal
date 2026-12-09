"""Evaluate one method under several parameter settings in parallel (for comparisons, 1c and 1d).

Example (from the project folder):
    .venv/bin/python -m task1_segmentation.sweep fusion '[{}, {"ellipse_method": "grow"}]'
    .venv/bin/python -m task1_segmentation.sweep a_kmeans '[{"k": 4}, {"k": 6}, {"k": 8}]' --csv k.csv

Prints the mean IoU per difficulty for every setting. Each worker process is limited to one
thread: OpenCV and NumPy otherwise start their own thread pools and the processes slow each
other down badly.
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .data import DIFFICULTIES, find_dataset, list_samples, load_image, load_mask  # noqa: E402
from .methods import get_method  # noqa: E402
from .metrics import confusion  # noqa: E402


def _run(job):
    cv2.setNumThreads(1)
    cfg_index, method_name, kwargs, key, image_path, mask_path = job
    result = get_method(method_name)(load_image(image_path), **kwargs)
    c = confusion(result.mask, load_mask(mask_path))
    return cfg_index, key, c.iou, c.tpr, c.fpr


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", help="Registered method name, e.g. fusion.")
    p.add_argument("configs", help='JSON list of keyword-argument dicts, e.g. \'[{}, {"k": 8}]\'.')
    p.add_argument("--dataset", help="Path to the extracted Dataset_25 folder.")
    p.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--csv", help="Optional per-image output CSV (config index, key, iou, tpr, fpr).")
    args = p.parse_args(argv)

    configs = json.loads(args.configs)
    samples = list_samples(find_dataset(args.dataset), args.difficulty or DIFFICULTIES)
    difficulty = {s.key: s.difficulty for s in samples}
    jobs = [(i, args.method, cfg, s.key, s.image_path, s.mask_path) for i, cfg in enumerate(configs) for s in samples]

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, row in enumerate(pool.map(_run, jobs, chunksize=4), 1):
            rows.append(row)
            if n % len(samples) == 0:
                print(f"  {n}/{len(jobs)} done, {time.time() - t0:.0f}s", flush=True)

    for i, cfg in enumerate(configs):
        ious = {d: [r[2] for r in rows if r[0] == i and difficulty[r[1]] == d] for d in DIFFICULTIES}
        all_iou = np.array([r[2] for r in rows if r[0] == i])
        parts = "  ".join(f"{d}={np.mean(v):.3f}" for d, v in ious.items() if v)
        print(f"{json.dumps(cfg):60s} {parts}  ALL={all_iou.mean():.3f}  IoU<0.5: {(all_iou < 0.5).sum()}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["config", "key", "iou", "tpr", "fpr"])
            w.writerows(rows)
    print(f"{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
