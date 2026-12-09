"""Method A: colour / region segmentation with Lab K-means (no shape model).

Pipeline (all clustering at a reduced working width for speed):
1. Light Gaussian blur, convert to CIE Lab. L is down-weighted so shading on the sphere
   matters less than chromaticity.
2. K-means on the valid (non-padding), non-black pixels. Black pixels are excluded so the
   padding and the black occluder squares do not distort the colour model.
3. Decide how AO-like each cluster c is, p(c) in [0, 1]:
   - Default, no colour knowledge: boundary connectivity (Zhu et al., "Saliency Optimization
     from Robust Background Detection", CVPR 2014).
         BndCon(c) = (#pixels of c touching the valid-region edge) / sqrt(#pixels of c)
     Background usually runs off the image edge; the AO mostly does not. Because the AO can
     touch the edge too (e.g. Hard/000119), the scale is relative: sigma = max(1, m * min_c BndCon).
         p_bnd(c) = exp(-BndCon(c)^2 / (2 sigma^2))
   - Optional known AO colour (Lab a,b reference, e.g. AO_COLOURS["globe"]):
         p_col(c) = exp(-|ab(c) - ab_ref|^2 / (2 (f * |ab_ref|)^2))
     combined as p = p_bnd * p_col ("product") or p = p_col ("colour_only").
4. Per-pixel score = sum_c softmax-weight(pixel, c) * p(c): a soft version of
   "is this pixel's colour cluster an AO cluster?". This is the map thresholded for ROC (1c).
5. mask = fill_holes(largest_component(opening(score >= threshold))) restricted to the valid
   region. Hole filling restores occluders that lie fully inside the AO.

Assumptions and known failure modes: AO colours must differ from the background colours;
the AO is one connected region that touches the image edge less than the background does.
Occluders cutting the outline cannot be recovered (no shape model; that is Method B2's job).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..morph import fill_holes, inner_boundary, largest_component, opening
from ..valid_region import valid_mask
from .base import SegResult

# Reference AO colours as Lab (a, b) chromaticity (OpenCV float Lab, a/b roughly -128..127).
# globe: median over colourful (chroma > 10) ground-truth pixels of Easy images 000000, 000005,
#        ..., 000080 (every 5th): hue -98 deg (blue), chroma 21. White clouds are not covered.
# sun:   median over the inner 70% of the sun disc in G12_Spinning.mp4 at t = 454 s:
#        hue 76 deg, chroma 52. Marshgate's warm background has a similar hue (about 81 deg) but
#        a much lower chroma (about 8), which is why a reference must carry both.
AO_COLOURS = {
    "globe": (-3.0, -21.3),
    "sun": (12.9, 50.8),
}


def a_kmeans(
    image_rgb: np.ndarray,
    *,
    k: int = 6,
    l_weight: float = 0.5,
    work_width: int = 320,
    bnd_sigma_mult: float = 1.5,
    ao_colour: str | tuple[float, float] | None = None,
    colour_mode: str = "product",
    colour_sigma_frac: float = 0.6,
    threshold: float = 0.5,
    open_radius_px: int = 4,
    seed: int = 0,
) -> SegResult:
    H, W = image_rgb.shape[:2]
    scale = min(1.0, work_width / W)
    small_size = (round(W * scale), round(H * scale))
    small = cv2.resize(image_rgb, small_size, interpolation=cv2.INTER_AREA)
    valid_full = valid_mask(image_rgb)
    valid = cv2.resize(valid_full.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST).astype(bool)
    usable = valid & (small.max(axis=2) > 8)

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    feat = lab * np.array([l_weight, 1.0, 1.0], np.float32)
    if usable.sum() < k:
        empty = np.zeros((H, W), bool)
        return SegResult(empty, np.zeros((H, W), np.float32), {"score_threshold": threshold, "failed": "no usable pixels"})

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    _, lbl, centres = cv2.kmeans(feat[usable], k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = np.full(usable.shape, -1, np.int32)
    labels[usable] = lbl.ravel()

    # Boundary connectivity per cluster (edge band = 2 px along the valid-region boundary).
    edge_band = inner_boundary(valid, width_px=2)
    area = np.bincount(lbl.ravel(), minlength=k).astype(float)
    on_edge = np.bincount(labels[edge_band & usable], minlength=k).astype(float)
    bndcon = on_edge / np.sqrt(np.maximum(area, 1.0))
    sigma = max(1.0, bnd_sigma_mult * float(bndcon.min()))
    p_bnd = np.exp(-bndcon**2 / (2 * sigma**2))

    p = p_bnd
    p_col = None
    if ao_colour is not None:
        ref = np.asarray(AO_COLOURS[ao_colour] if isinstance(ao_colour, str) else ao_colour, np.float32)
        col_sigma = colour_sigma_frac * float(np.linalg.norm(ref))
        dist2 = ((centres[:, 1:] - ref) ** 2).sum(axis=1)  # a, b are unweighted in feat
        p_col = np.exp(-dist2 / (2 * col_sigma**2))
        if colour_mode == "product":
            p = p_bnd * p_col
        elif colour_mode == "colour_only":
            p = p_col
        else:
            raise ValueError(f"colour_mode must be 'product' or 'colour_only', not {colour_mode!r}")
        p = p / max(float(p.max()), 1e-6)  # the most AO-like cluster gets 1

    # Soft assignment of every pixel to the clusters, temperature from the data.
    d2 = ((feat[..., None, :] - centres[None, None]) ** 2).sum(axis=-1)
    tau = float(np.median(d2.min(axis=-1)[usable])) + 1e-6
    w = np.exp(-(d2 - d2.min(axis=-1, keepdims=True)) / tau)
    w /= w.sum(axis=-1, keepdims=True)
    score_small = (w * p).sum(axis=-1).astype(np.float32)
    score_small[~valid] = 0.0
    score = cv2.resize(score_small, (W, H), interpolation=cv2.INTER_LINEAR)

    mask = postprocess(score >= threshold, valid_full, open_radius_px)
    info = {
        "score_threshold": threshold,
        "mode": "adaptive" if ao_colour is None else f"colour:{ao_colour}:{colour_mode}",
        "bndcon": bndcon.round(2).tolist(),
        "p_cluster": p.round(3).tolist(),
        "centres_lab": (centres / np.array([l_weight, 1, 1])).round(1).tolist(),
    }
    if p_col is not None:
        info["p_colour"] = p_col.round(3).tolist()
    return SegResult(mask=mask, score=score, info=info)


def postprocess(raw: np.ndarray, valid: np.ndarray, open_radius_px: int = 4) -> np.ndarray:
    """Clean a thresholded score map into one solid AO region inside the valid area."""
    return fill_holes(largest_component(opening(raw, open_radius_px))) & valid
