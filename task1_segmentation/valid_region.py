"""Detect the black padding introduced by the dataset's rotation/perspective augmentation.

Most dataset images (66/85 Easy, 105/115 Medium, 154/155 Hard) contain pure-black (0, 0, 0)
padding connected to the image border. The ground truth is clipped where the AO meets this
padding, and the padding boundary produces strong straight edges that are not AO outline.
Methods should therefore (a) never predict AO inside the padding and (b) ignore edges in a
thin band along the padding boundary.

Two steps:
1. Raw padding = pure-black pixels 8-connected to the image border.
2. Valid region = convex hull of the non-padding pixels.
Step 2 is needed because black occluder squares painted on the AO are also (0, 0, 0). They can
reach the border through thin black lines or dark background, or touch the frame directly
(e.g. Hard/000094), and step 1 alone then deletes them. The augmentations are rotations and
perspective warps, which keep the real image content convex, so the hull restores those
squares while still excluding the padding.

Checked on all 355 images: 0 ground-truth AO pixels fall inside padding_mask; about 8% of the
raw padding is re-admitted as valid (dark background or slightly non-convex warps).

Use padding_mask / valid_mask to clip predicted masks. Use raw_padding_mask to suppress edges:
the outlines of both the padding and the black occluders are not AO outline.
"""
from __future__ import annotations

import cv2
import numpy as np


def raw_padding_mask(image_rgb: np.ndarray, max_value: int = 0) -> np.ndarray:
    """Pure-black pixels 8-connected to the image border (padding, plus any border-touching black)."""
    dark =(image_rgb.max(axis=2) <= max_value).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark, connectivity=8)
    if n <= 1:
        return np.zeros(dark.shape, bool)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    return np.isin(labels, border)


def padding_mask(image_rgb: np.ndarray, max_value: int = 0) -> np.ndarray:
    """Augmentation padding: everything outside the convex hull of the real image content."""
    raw = raw_padding_mask(image_rgb, max_value)
    if not raw.any():
        return raw
    content = (~raw).astype(np.uint8)
    contours, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return raw
    hull = cv2.convexHull(np.concatenate(contours))
    valid = np.zeros_like(content)
    cv2.fillPoly(valid, [hull], 1)
    return ~valid.astype(bool)


def valid_mask(image_rgb: np.ndarray, erode_px: int = 0, max_value: int = 0) -> np.ndarray:
    """Real image content (not padding). erode_px > 0 shrinks it to drop the interpolated fringe."""
    valid = ~padding_mask(image_rgb, max_value)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        # Pad with "invalid" so the image frame itself also counts as a boundary to erode from.
        padded = cv2.copyMakeBorder(valid.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        valid = cv2.erode(padded, k)[1:-1, 1:-1].astype(bool)
    return valid
