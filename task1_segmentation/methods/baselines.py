"""Trivial reference methods used to sanity-check the evaluation pipeline."""
from __future__ import annotations

import numpy as np

from ..valid_region import valid_mask
from .base import SegResult


def all_valid(image_rgb: np.ndarray) -> SegResult:
    """Predict every non-padding pixel as AO: TPR = 1 and a floor for IoU."""
    valid = valid_mask(image_rgb)
    return SegResult(mask=valid, score=valid.astype(float), info={"score_threshold": 0.5})
