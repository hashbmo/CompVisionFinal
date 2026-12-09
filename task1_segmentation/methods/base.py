"""Common interface for every Task 1 extraction method.

A method is a function   segment(image_rgb, **params) -> SegResult

- mask:  final binary AO mask, bool (H, W).
- score: optional float (H, W) map, higher = more AO-like. `mask` is obtained by thresholding
         it at `info["score_threshold"]` and then applying the method's clean-up (e.g.
         a_kmeans.postprocess), so the mask is not exactly `score >= threshold`. Task 1c sweeps
         this threshold to draw ROC curves (re-running the clean-up for each threshold), so each
         method's score is its single "key parameter" in disguise:
           Method A (a_kmeans, colour / region) -> per-pixel colour-similarity score in [0, 1]
           Method B (b_hough, edges + shape)    -> 1 - normalised elliptical radius, so the
                                                   threshold 1 - s scales the outline by s
- info:  anything worth logging (fitted circle/ellipse, confidence, fallbacks used, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SegResult:
    mask: np.ndarray
    score: np.ndarray | None = None
    info: dict = field(default_factory=dict)
