"""Pixel-level evaluation: confusion counts, IoU / Dice / TPR / FPR, and pooled ROC curves.

AO pixels are the positive class. By default every pixel of the original image is scored,
including the black padding (evaluate.py; IoU does not depend on this). `region` restricts the
count to a pixel subset: the Task 1c ROC uses the valid (non-padding) region, because padding is
never AO and would only inflate TN and so shrink every FPR.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _ratio(num: float, den: float) -> float:
    return float(num) / den if den else float("nan")


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: "Confusion") -> "Confusion":
        return Confusion(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def iou(self) -> float:
        return _ratio(self.tp, self.tp + self.fp + self.fn)

    @property
    def dice(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def tpr(self) -> float:  # recall: share of true AO pixels that were found
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def fpr(self) -> float:  # share of true background pixels wrongly marked as AO
        return _ratio(self.fp, self.fp + self.tn)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def youden_j(self) -> float:
        return self.tpr - self.fpr


def confusion(pred: np.ndarray, gt: np.ndarray, region: np.ndarray | None = None) -> Confusion:
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction shape {pred.shape} != ground truth shape {gt.shape}")
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if region is not None:
        region = region.astype(bool)
        pred, gt = pred[region], gt[region]
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return Confusion(tp, fp, fn, gt.size - tp - fp - fn)


class RocAccumulator:
    """Pooled (micro) ROC over many images for the rule "AO if score >= threshold".

    Instead of storing every score map, each update adds a histogram of the scores of positive
    and negative pixels, so TP/FP at every threshold can be read off at the end.
    """

    def __init__(self, thresholds):
        self.thresholds = np.sort(np.asarray(thresholds, dtype=float))
        self._edges = np.append(self.thresholds, np.inf)
        self._pos = np.zeros(len(self.thresholds), np.int64)
        self._neg = np.zeros(len(self.thresholds), np.int64)
        self.n_pos = 0
        self.n_neg = 0

    def update(self, score: np.ndarray, gt: np.ndarray) -> None:
        gt = gt.astype(bool)
        self._pos += np.histogram(score[gt], bins=self._edges)[0]
        self._neg += np.histogram(score[~gt], bins=self._edges)[0]
        self.n_pos += int(gt.sum())
        self.n_neg += int((~gt).sum())

    def counts(self):
        """TP and FP for each threshold (pixels with score >= threshold are predicted AO)."""
        tp = np.cumsum(self._pos[::-1])[::-1]
        fp = np.cumsum(self._neg[::-1])[::-1]
        return tp, fp

    def curve(self):
        tp, fp = self.counts()
        tpr = tp / self.n_pos if self.n_pos else np.full(len(tp), np.nan)
        fpr = fp / self.n_neg if self.n_neg else np.full(len(fp), np.nan)
        return fpr, tpr

    def auc(self) -> float:
        """Trapezoidal area over the observed operating points only (no artificial end points)."""
        fpr, tpr = self.curve()
        order = np.argsort(fpr, kind="stable")
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        return float(trapezoid(tpr[order], fpr[order]))
