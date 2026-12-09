"""Method B2: edge evidence + shape model (robust circle first, ellipse when supported).

Pipeline (fitting at a reduced working width; the mask is rendered at full resolution):
1. Edges: Gaussian blur + Canny (Lecture 4A) with per-image thresholds taken from the gradient
   magnitude distribution. Edges near pure-black regions (augmentation padding and black
   occluder squares) are discarded: their outlines are not the AO outline. Edge pixels on long
   straight segments (probabilistic Hough lines, >= 15% of the image width) are also removed:
   architecture is straight, the AO outline is curved.
2. Circle-centre Hough voting (Lecture 4A, "Hough transform for circles": the gradient at an
   edge pixel points to/away from the centre). Each edge pixel votes along its gradient line,
   in both directions, for radii in [r_min, r_max]. The accumulator extends r_max beyond the
   image so that centres outside the frame (AO mostly out of view) can be found.
   OpenCV's HoughCircles cannot do this, hence the small custom implementation.
3. Candidate scoring: for each accumulator peak, choose the radius with the most edge pixels
   whose gradient is radial (|cos| > align_cos) and lie on the circle. Score =
   support x coverage, where coverage = support / visible circumference. This prefers long,
   well-covered outlines over small bright lamps or random arcs. Radii whose circle is less
   than 30% visible are ignored (a short arc cannot determine a circle).
4. Refinement: least-squares circle on the inliers (iterated, tolerance shrinking). Then an
   ellipse by RANSAC (default): 5-point fits from well-spread edge pixels near the circle, keep the
   hypothesis with most normal-aligned inliers, polish by least squares. ("grow", the older local
   alternative, refits iteratively from the circle and cannot reach outline far from it:
   fusion mean IoU 0.729 vs 0.791 with RANSAC.) The ellipse replaces the circle only if it gains
   support and its axis ratio is plausible ("auto" model selection).
5. Output: mask = inside the fitted outline scaled by `scale` (default 1) AND valid region (the
   outline may leave the frame). score = 1 - rho, where rho is the normalised elliptical radius
   (0 at the centre, 1 on the outline), so "score >= 1 - s" is the outline scaled by s about its
   centre. The Task 1c ROC sweeps s: nested masks, and the same relative change for a small and a
   large AO (a pixel offset would not be).

Failure modes to expect: no clear outline (low contrast, heavy blur), strong circular
distractors (lamps, round windows), very short visible arcs (AO almost out of frame).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..morph import disk
from ..valid_region import raw_padding_mask, valid_mask
from .base import SegResult


def _straight_line_mask(edges, min_len_px):
    """Pixels on long straight edge segments (probabilistic Hough lines, Lecture 4A)."""
    lines = cv2.HoughLinesP(edges.astype(np.uint8) * 255, 1, np.pi / 180, threshold=int(0.5 * min_len_px),
                            minLineLength=min_len_px, maxLineGap=3)
    out = np.zeros(edges.shape, np.uint8)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=3)
    return out.astype(bool)


def _edges(gray_u8, valid, suppress, high_pct, low_ratio, line_min_len_px=0):
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    region = valid & ~suppress
    high = float(np.percentile(mag[region], high_pct)) if region.any() else 1.0
    high = max(high, 1.0)
    edges = cv2.Canny(gray_u8, low_ratio * high, high, L2gradient=True).astype(bool)
    edges &= region & (mag > 0)
    if line_min_len_px > 0:
        edges &= ~_straight_line_mask(edges, line_min_len_px)
    ys, xs = np.nonzero(edges)
    pts = np.c_[xs, ys].astype(np.float32)
    grad = np.c_[gx[ys, xs], gy[ys, xs]] / mag[ys, xs, None]
    return pts, grad.astype(np.float32), edges


def _hough_centres(pts, grad, shape, r_min, r_max, r_step, bin_px, n_peaks, max_pts=25000, seed=0):
    H, W = shape
    if len(pts) > max_pts:
        sel = np.random.default_rng(seed).choice(len(pts), max_pts, replace=False)
        pts, grad = pts[sel], grad[sel]
    radii = np.arange(r_min, r_max, r_step, dtype=np.float32)
    pad = r_max
    Wa, Ha = int((W + 2 * pad) / bin_px) + 1, int((H + 2 * pad) / bin_px) + 1
    acc = np.zeros(Ha * Wa, np.float64)
    for sign in (1.0, -1.0):
        cx = pts[:, 0:1] + sign * grad[:, 0:1] * radii[None]
        cy = pts[:, 1:2] + sign * grad[:, 1:2] * radii[None]
        ix = ((cx + pad) / bin_px).astype(np.int32)
        iy = ((cy + pad) / bin_px).astype(np.int32)
        ok = (ix >= 0) & (ix < Wa) & (iy >= 0) & (iy < Ha)
        acc += np.bincount((iy[ok] * Wa + ix[ok]).ravel(), minlength=Ha * Wa)
    acc = cv2.GaussianBlur(acc.reshape(Ha, Wa).astype(np.float32), (0, 0), 1.5)
    peaks = (acc == cv2.dilate(acc, disk(3))) & (acc > 0)
    iy, ix = np.nonzero(peaks)
    order = np.argsort(acc[iy, ix])[::-1][:n_peaks]
    centres = np.c_[ix[order] * bin_px - pad + bin_px / 2, iy[order] * bin_px - pad + bin_px / 2]
    return centres.astype(np.float32), acc


def _visible_fraction(cx, cy, radii, usable):
    H, W = usable.shape
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False, dtype=np.float32)
    x = np.rint(cx + radii[:, None] * np.cos(t)[None]).astype(int)
    y = np.rint(cy + radii[:, None] * np.sin(t)[None]).astype(int)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    vis = np.zeros_like(inside)
    vis[inside] = usable[y[inside], x[inside]]
    return vis.mean(axis=1)


def _best_radius(centre, pts, grad, r_min, r_max, usable, align_cos, tol, min_visible, cov_power=1.0):
    v = pts - centre
    d = np.hypot(v[:, 0], v[:, 1])
    cos = np.abs((grad * v).sum(axis=1)) / np.maximum(d, 1e-6)
    aligned = cos > align_cos
    hist = np.bincount(np.clip(d[aligned], 0, r_max + tol).astype(int), minlength=int(r_max + tol) + 1)
    support = np.convolve(hist, np.ones(2 * tol + 1), mode="same")
    radii = np.arange(r_min, r_max, dtype=np.float32)
    sup = support[radii.astype(int)]
    vis = _visible_fraction(centre[0], centre[1], radii, usable)
    visible_len = 2 * np.pi * radii * vis
    coverage = np.minimum(sup / np.maximum(visible_len, 1.0), 1.0)
    score = sup * coverage**cov_power * (vis >= min_visible)
    i = int(np.argmax(score))
    return float(radii[i]), float(score[i]), float(coverage[i])


def _fit_circle(p):
    A = np.c_[2 * p, np.ones(len(p))]
    x, *_ = np.linalg.lstsq(A, (p**2).sum(axis=1), rcond=None)
    c = x[:2]
    return c, float(np.sqrt(max(x[2] + c @ c, 1e-6)))


def _ellipse_frame(pts, e):
    (cx, cy), (w, h), ang = e
    a, b = w / 2, h / 2
    t = np.deg2rad(ang)
    ct, st = np.cos(t), np.sin(t)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    return xr, yr, a, b, ct, st


def _ellipse_inliers(pts, grad, e, tol, align_cos):
    xr, yr, a, b, ct, st = _ellipse_frame(pts, e)
    rho = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    r = np.hypot(xr, yr)
    dist = np.abs(r - r / np.maximum(rho, 1e-6))  # radial distance to the ellipse
    nx, ny = xr / a**2, yr / b**2                  # outward normal in the ellipse frame
    nxw, nyw = nx * ct - ny * st, nx * st + ny * ct
    nn = np.maximum(np.hypot(nxw, nyw), 1e-9)
    cos = np.abs(grad[:, 0] * nxw + grad[:, 1] * nyw) / nn
    return (dist < tol) & (cos > align_cos)


def _circle_as_ellipse(c, r):
    return ((float(c[0]), float(c[1])), (2 * r, 2 * r), 0.0)


def _ransac_ellipse(pts, grad, c, r, *, band_frac=0.25, pool_cos=0.8, align_cos=0.9, iters=300,
                    n_sectors=12, min_axis_ratio=0.45, seed=0):
    """RANSAC ellipse around an approximate circle (c, r).

    Pool = edge pixels within +-band_frac*r of the circle whose gradient roughly points along the
    radius. Each hypothesis fits an ellipse to 5 pool points taken from 5 different angular sectors
    (well spread points give a well-conditioned fit); implausible ellipses are discarded; the one
    with the most normal-aligned inliers wins and is polished by least squares on its inliers.
    Unlike the growth loop it does not depend on starting close to the answer."""
    c = np.asarray(c, np.float64)
    v = pts - c
    d = np.hypot(v[:, 0], v[:, 1])
    cos = np.abs((grad * v).sum(axis=1)) / np.maximum(d, 1e-6)
    pool = (np.abs(d - r) < band_frac * r) & (cos > pool_cos)
    P, G = pts[pool], grad[pool]
    if len(P) < 20:
        return None
    sector = (((np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]) + np.pi) / (2 * np.pi)) * n_sectors).astype(int) % n_sectors
    by_sector = [np.flatnonzero(sector == k) for k in range(n_sectors)]
    filled = [k for k in range(n_sectors) if len(by_sector[k])]
    if len(filled) < 5:
        return None
    rng = np.random.default_rng(seed)
    tol = max(2.0, 0.02 * r)
    best, best_n = None, -1
    for _ in range(iters):
        idx = [rng.choice(by_sector[k]) for k in rng.choice(filled, 5, replace=False)]
        try:
            e = cv2.fitEllipseDirect(P[idx].reshape(-1, 1, 2))
        except cv2.error:
            continue
        (ex, ey), (ew, eh), _ = e
        if not np.isfinite([ex, ey, ew, eh]).all() or min(ew, eh) <= 0:
            continue
        mean_r = np.sqrt(ew * eh) / 2
        if (min(ew, eh) / max(ew, eh) < min_axis_ratio or not (0.6 * r < mean_r < 1.6 * r)
                or np.hypot(ex - c[0], ey - c[1]) > 0.5 * r):
            continue
        n = int(_ellipse_inliers(P, G, e, tol, align_cos).sum())
        if n > best_n:
            best, best_n = e, n
    if best is None:
        return None
    for _ in range(2):  # least-squares polish on all inliers of the winner
        inl = _ellipse_inliers(pts, grad, best, tol, align_cos)
        if inl.sum() < 6:
            break
        new = cv2.fitEllipseDirect(pts[inl].reshape(-1, 1, 2))
        if min(new[1]) <= 0 or min(new[1]) / max(new[1]) < min_axis_ratio:
            break
        best = new
    return best


@dataclass
class EdgeContext:
    """Everything the shape-fitting steps need, at the working resolution."""
    full_shape: tuple[int, int]
    scale: float              # working / full resolution
    pts: np.ndarray           # (N, 2) edge pixel coordinates (x, y)
    grad: np.ndarray          # (N, 2) unit gradient at those pixels
    usable: np.ndarray        # working-res bool: valid and not next to black regions
    valid_full: np.ndarray    # full-res valid region
    r_min: int
    r_max: int


def prepare(image_rgb, *, work_width=640, blur_sigma=2.0, canny_high_pct=90.0, canny_low_ratio=0.5,
            line_min_frac=0.15, r_min_frac=0.04, r_max_frac=0.9) -> EdgeContext:
    H, W = image_rgb.shape[:2]
    s = min(1.0, work_width / W)
    size = (round(W * s), round(H * s))
    small = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), blur_sigma)
    valid_full = valid_mask(image_rgb)
    valid = cv2.resize(valid_full.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    black = cv2.resize(raw_padding_mask(image_rgb).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    black |= (small.max(axis=2) <= 8).astype(np.uint8)     # also black occluders inside the image
    suppress = cv2.dilate(black, disk(4)).astype(bool)
    pts, grad, _ = _edges(gray, valid, suppress, canny_high_pct, canny_low_ratio, int(line_min_frac * w))
    short, long_ = min(h, w), max(h, w)
    return EdgeContext((H, W), s, pts, grad, valid & ~suppress, valid_full,
                       max(5, int(r_min_frac * short)), int(r_max_frac * long_))


def circle_candidates(ctx: EdgeContext, *, n_candidates=10, align_cos=0.9, min_visible=0.3, cov_power=1.0):
    """Hough centre peaks, each with its best radius. Returns [(centre, r, score, coverage)], best first."""
    if len(ctx.pts) < 20:
        return []
    centres, _ = _hough_centres(ctx.pts, ctx.grad, ctx.usable.shape, ctx.r_min, ctx.r_max,
                                r_step=2, bin_px=4, n_peaks=n_candidates)
    out = []
    for c in centres:
        r, score, cov = _best_radius(c, ctx.pts, ctx.grad, ctx.r_min, ctx.r_max, ctx.usable,
                                     align_cos, 3, min_visible, cov_power)
        if score > 0:
            out.append((c.astype(np.float64), r, score, cov))
    return sorted(out, key=lambda t: -t[2])


def refine(ctx: EdgeContext, c, r, *, align_cos=0.9, model="auto", min_axis_ratio=0.45, ellipse_gain=1.05,
           min_inliers=10, ellipse_method="ransac"):
    """Least-squares circle on aligned edge inliers, then grow an ellipse ("auto": keep it only if it
    gains support). Returns (ellipse_in_working_px, kind, support_circle, support_ellipse)."""
    pts, grad = ctx.pts, ctx.grad
    c = np.asarray(c, np.float64)
    for tol in (max(3.0, 0.04 * r), max(2.0, 0.025 * r), max(1.5, 0.015 * r)):
        inl = _ellipse_inliers(pts, grad, _circle_as_ellipse(c, r), tol, align_cos)
        if inl.sum() < min_inliers:
            break
        c, r = _fit_circle(pts[inl].astype(np.float64))
    circle = _circle_as_ellipse(c, r)
    support_c = int(_ellipse_inliers(pts, grad, circle, max(2.0, 0.02 * r), align_cos).sum())
    if model == "circle":
        return circle, "circle", support_c, None
    e = circle
    if ellipse_method == "ransac":
        e = _ransac_ellipse(pts, grad, c, r, align_cos=align_cos, min_axis_ratio=min_axis_ratio) or circle
    else:  # "grow": local iterative refit starting from the circle
        for _ in range(6):
            a_b = np.sqrt(e[1][0] * e[1][1]) / 2
            inl = _ellipse_inliers(pts, grad, e, max(2.0, 0.03 * a_b), align_cos)
            if inl.sum() < max(min_inliers, 6):
                break
            new = cv2.fitEllipseDirect(pts[inl].reshape(-1, 1, 2))
            if min(new[1]) <= 0 or min(new[1]) / max(new[1]) < min_axis_ratio:
                break
            e = new
    support_e = int(_ellipse_inliers(pts, grad, e, max(2.0, 0.02 * np.sqrt(e[1][0] * e[1][1]) / 2), align_cos).sum())
    ratio = min(e[1]) / max(e[1])
    if model == "ellipse" or (support_e >= ellipse_gain * support_c and ratio >= min_axis_ratio):
        return e, "ellipse", support_c, support_e
    return circle, "circle", support_c, support_e


def to_full_res(ctx: EdgeContext, ellipse):
    (cx, cy), (ew, eh), ang = ellipse
    s = ctx.scale
    return ((cx / s, cy / s), (ew / s, eh / s), ang)


def render(full_shape, ellipse_full, valid_full, scale=1.0):
    """Mask of the ellipse scaled by `scale` about its centre (within valid), and score = 1 - rho
    (rho = normalised elliptical radius, 1 on the outline): mask == (score >= 1 - scale) & valid."""
    H, W = full_shape
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    xr, yr, a, b, _, _ = _ellipse_frame(np.c_[X.ravel(), Y.ravel()], ellipse_full)
    rho = np.sqrt((xr / a) ** 2 + (yr / b) ** 2).reshape(H, W)
    score = (1.0 - rho).astype(np.float32)
    return (rho <= scale) & valid_full, score


def ellipse_info(ellipse_full):
    (cx, cy), (ew, eh), ang = ellipse_full
    return {"centre": [float(cx), float(cy)], "axes": [float(ew), float(eh)], "angle_deg": float(ang)}


def b_hough(
    image_rgb: np.ndarray,
    *,
    work_width: int = 640,
    blur_sigma: float = 2.0,
    canny_high_pct: float = 90.0,
    canny_low_ratio: float = 0.5,
    line_min_frac: float = 0.15,
    r_min_frac: float = 0.04,
    r_max_frac: float = 0.9,
    n_candidates: int = 10,
    align_cos: float = 0.9,
    min_visible: float = 0.3,
    cov_power: float = 1.0,
    model: str = "auto",
    min_axis_ratio: float = 0.45,
    ellipse_gain: float = 1.05,
    ellipse_method: str = "ransac",
    scale: float = 1.0,
) -> SegResult:
    ctx = prepare(image_rgb, work_width=work_width, blur_sigma=blur_sigma, canny_high_pct=canny_high_pct,
                  canny_low_ratio=canny_low_ratio, line_min_frac=line_min_frac,
                  r_min_frac=r_min_frac, r_max_frac=r_max_frac)
    info = {"score_threshold": 1.0 - scale, "n_edge_px": int(len(ctx.pts))}
    cands = circle_candidates(ctx, n_candidates=n_candidates, align_cos=align_cos,
                              min_visible=min_visible, cov_power=cov_power)
    if not cands:
        H, W = ctx.full_shape
        return SegResult(np.zeros((H, W), bool), np.full((H, W), -1e3, np.float32), {**info, "failed": "no circle"})
    c, r, hough_score, coverage = cands[0]
    e, kind, sup_c, sup_e = refine(ctx, c, r, align_cos=align_cos, model=model, min_axis_ratio=min_axis_ratio,
                                   ellipse_gain=ellipse_gain, ellipse_method=ellipse_method)
    full = to_full_res(ctx, e)
    mask, score = render(ctx.full_shape, full, ctx.valid_full, scale)
    info.update({"model": kind, "ellipse_full_res": ellipse_info(full), "support_circle": sup_c,
                 "support_ellipse": sup_e, "hough_score": hough_score, "coverage": coverage})
    return SegResult(mask=mask, score=score, info=info)


def edge_coverage(ctx: EdgeContext, ellipse, align_cos=0.9):
    """Share of the visible outline (inside the usable region) backed by normal-aligned edge pixels.
    Returns (coverage in [0, 1], visible fraction of the outline)."""
    (cx, cy), (w, h), ang = ellipse
    a, b = w / 2, h / 2
    if not (np.isfinite([cx, cy, a, b]).all() and a > 0 and b > 0):
        return 0.0, 0.0
    support = int(_ellipse_inliers(ctx.pts, ctx.grad, ellipse, max(2.0, 0.02 * np.sqrt(a * b)), align_cos).sum())
    t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    th = np.deg2rad(ang)
    x = np.rint(cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)).astype(int)
    y = np.rint(cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)).astype(int)
    H, W = ctx.usable.shape
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    vis = np.zeros(len(t), bool)
    vis[inside] = ctx.usable[y[inside], x[inside]]
    frac = float(vis.mean())
    perimeter = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))  # Ramanujan
    visible_len = perimeter * frac
    if visible_len < 10:
        return 0.0, frac
    return min(support / visible_len, 1.0), frac
