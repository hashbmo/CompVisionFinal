"""Overlay figures for qualitative results (Task 1a/1b/1d examples)."""
from __future__ import annotations

import cv2
import numpy as np

PRED_COLOUR = (255, 60, 40)   # red outline: prediction
GT_COLOUR = (0, 230, 120)     # green outline: ground truth


def overlay(image_rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray | None = None,
            thickness: int = 3, tint: float = 0.25) -> np.ndarray:
    """Return an RGB image with the predicted region tinted and outlines drawn."""
    out = image_rgb.copy()
    if tint > 0:
        region = pred.astype(bool)
        out[region] = ((1 - tint) * out[region] + tint * np.array(PRED_COLOUR)).astype(np.uint8)
    for m, colour in ((gt, GT_COLOUR), (pred, PRED_COLOUR)):
        if m is None:
            continue
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, thickness)
    return out


def save_rgb(path, image_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
