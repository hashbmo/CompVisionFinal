"""Shared helpers for Task 2: calibration loading, per-frame AO measurement, video/image inputs.

Builds on:
  - task1_segmentation (the `fusion` method gives the mask and, when the shape branch wins,
    the fitted ellipse in info["ellipse_full_res"]).
  - w3_calibration.py (writes calibration_data.npz with camera_matrix, dist_coeffs, image_size).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from task1_segmentation.data import load_image
from task1_segmentation.methods import get_method

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_DIR / "results" / "task2"
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def find_calibration(explicit: str | None = None) -> Path:
    """calibration_data.npz as written by w3_calibration.py (searched in a few obvious places)."""
    cands = [Path(explicit)] if explicit else []
    cands += [Path("calibration_data.npz"), Path(__file__).parent / "calibration_data.npz",
              PROJECT_DIR / "calibration_data.npz"]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("calibration_data.npz not found. Run w3_calibration.py first or pass --calib PATH.")


def load_calibration(path: str | None, frame_size: tuple[int, int] | None = None):
    """Return (K, dist). frame_size = (width, height) of the images you will measure.

    Distortion coefficients live in normalised coordinates, so a calibration done at a different
    resolution (same aspect ratio) is reused by scaling K only. A portrait/landscape mismatch is an error:
    recalibrate in the orientation you shoot in.
    """
    d = np.load(find_calibration(path))
    K = d["camera_matrix"].astype(np.float64)
    dist = d["dist_coeffs"].astype(np.float64).ravel()
    if frame_size is not None and "image_size" in d:
        cw, ch = (int(v) for v in d["image_size"])
        w, h = frame_size
        if (cw, ch) != (w, h):
            if (cw > ch) != (w > h):
                raise SystemExit(f"Calibration is {cw}x{ch} but frames are {w}x{h}: portrait/landscape mismatch. "
                                 "Recalibrate in the orientation you shoot in.")
            if abs(cw / ch - w / h) > 0.01:
                print(f"WARNING: calibration {cw}x{ch} vs frames {w}x{h}: different aspect ratio (crop?). K may be wrong.")
            K = K.copy()
            K[0] *= w / cw
            K[1] *= h / ch
            print(f"Calibration rescaled from {cw}x{ch} to {w}x{h}.")
    return K, dist


def undistort_points(pts, K, dist) -> np.ndarray:
    """Pixel points -> undistorted pixel points (same K). Shape (N, 2)."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, K, dist, P=K).reshape(-1, 2)


DEFAULT_METHOD = "fusion_sun"  # orange AO ("sun"); use "fusion" for the blue globe / unknown colour


def fit_circle_visible_arc(mask: np.ndarray, border: int = 3):
    """Least-squares (Kasa) circle through the mask outline points that are NOT on the image border.

    When the AO is cut off by the frame (as in the top of our rail photos) the mask centroid is biased,
    but the visible arc still determines the centre. Returns (cx, cy, r, n_points) or NaNs.
    """
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    nan = (np.nan, np.nan, np.nan, 0)
    if not cnts:
        return nan
    pts = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    ok = (pts[:, 0] > border) & (pts[:, 0] < w - 1 - border) & (pts[:, 1] > border) & (pts[:, 1] < h - 1 - border)
    pts = pts[ok]
    for _ in range(3):
        if len(pts) < 20:
            return nan
        A = np.c_[pts, np.ones(len(pts))]
        b = -(pts ** 2).sum(1)
        a1, a2, a3 = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = -a1 / 2, -a2 / 2
        r2 = cx * cx + cy * cy - a3
        if r2 <= 0:
            return nan
        r = np.sqrt(r2)
        res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = res < max(2.0, 2.5 * 1.4826 * np.median(res))
        if keep.all():
            break
        pts = pts[keep]
    return float(cx), float(cy), float(r), int(len(pts))


def measure_frame(image_rgb: np.ndarray, method: str = DEFAULT_METHOD, params: dict | None = None) -> dict:
    """Run a Task 1 method and extract the quantities Task 2 needs (all in full-resolution pixels).

    centroid_*  : centroid of the binary mask (image moments). Biased when the mask is clipped by the frame
                  edge or by occluders, because the mask only contains the visible part.
    ellipse_*   : centre of the fitted outline (only when fusion's shape branch won). Robust to clipping.
    """
    res = get_method(method)(image_rgb, **(params or {}))
    return measure_from_mask(res.mask, res.info)


def measure_from_mask(mask: np.ndarray, info: dict | None = None) -> dict:
    info = info or {}
    res = type("R", (), {"mask": mask, "info": info})
    m = cv2.moments(res.mask.astype(np.uint8), binaryImage=True)
    out = {"found": m["m00"] > 0, "decision": res.info.get("decision", ""), "area_frac": float(res.mask.mean()),
           "centroid_x": np.nan, "centroid_y": np.nan,
           "ellipse_x": np.nan, "ellipse_y": np.nan, "ellipse_w": np.nan, "ellipse_h": np.nan, "ellipse_angle": np.nan}
    if m["m00"] > 0:
        out["centroid_x"], out["centroid_y"] = m["m10"] / m["m00"], m["m01"] / m["m00"]
    e = res.info.get("ellipse_full_res")
    if e:
        out.update(ellipse_x=e["centre"][0], ellipse_y=e["centre"][1], ellipse_w=e["axes"][0],
                   ellipse_h=e["axes"][1], ellipse_angle=e["angle_deg"])
    out["arc_x"], out["arc_y"], out["arc_r"], out["arc_n"] = fit_circle_visible_arc(res.mask)
    out["_mask"] = res.mask
    return out


def best_centre(meas: dict) -> tuple[float, float, str]:
    """Preferred centre of the whole AO.

    1. fitted ellipse centre, if the shape branch won AND it agrees with the visible-arc circle fit
       (guards against fusion locking onto a wrong large outline, which happened on one of our rail photos);
    2. else the visible-arc circle centre;
    3. else the mask centroid.
    """
    ex, ey, ax_, ay, ar = meas["ellipse_x"], meas["ellipse_y"], meas["arc_x"], meas["arc_y"], meas["arc_r"]
    if np.isfinite(ex) and np.isfinite(ax_):
        if np.hypot(ex - ax_, ey - ay) < 0.25 * ar:
            return ex, ey, "ellipse"
        return ax_, ay, "arc"
    if np.isfinite(ex):
        return ex, ey, "ellipse"
    if np.isfinite(ax_):
        return ax_, ay, "arc"
    return meas["centroid_x"], meas["centroid_y"], "centroid"


def outline_radius_px(meas: dict) -> float:
    """Apparent radius of the AO in pixels: visible-arc circle radius, else the ellipse minor semi-axis."""
    if np.isfinite(meas["arc_r"]):
        return meas["arc_r"]
    if np.isfinite(meas["ellipse_w"]):
        return 0.5 * min(meas["ellipse_w"], meas["ellipse_h"])
    return float("nan")


def draw_centres(image_rgb: np.ndarray, meas: dict) -> np.ndarray:
    """Overlay the mask outline, mask centroid (red +) and ellipse centre (cyan x)."""
    out = image_rgb.copy()
    cnts, _ = cv2.findContours(meas["_mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 60, 40), 3)
    r = max(6, image_rgb.shape[1] // 60)
    if np.isfinite(meas["centroid_x"]):
        cv2.drawMarker(out, (int(round(meas["centroid_x"])), int(round(meas["centroid_y"]))), (255, 0, 0),
                       cv2.MARKER_CROSS, 2 * r, 3)
    if np.isfinite(meas["ellipse_x"]):
        cv2.drawMarker(out, (int(round(meas["ellipse_x"])), int(round(meas["ellipse_y"]))), (0, 220, 255),
                       cv2.MARKER_TILTED_CROSS, 2 * r, 3)
    if np.isfinite(meas["arc_x"]):
        cv2.circle(out, (int(round(meas["arc_x"])), int(round(meas["arc_y"]))), int(round(meas["arc_r"])), (255, 255, 0), 2)
        cv2.drawMarker(out, (int(round(meas["arc_x"])), int(round(meas["arc_y"]))), (255, 255, 0), cv2.MARKER_DIAMOND, 2 * r, 3)
    return out


def sample_inputs(path: str, n_video_frames: int = 5):
    """Yield (label, rgb) from an image file, or n evenly spaced frames from a video file."""
    if str(path).lower().endswith(VIDEO_EXT):
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(0, max(total - 1, 0), n_video_frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, bgr = cap.read()
            if ok:
                yield f"{Path(path).stem}_f{i}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cap.release()
    else:
        yield Path(path).stem, load_image(path)


def save_rgb(path, rgb) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


class ColourSeededTracker:
    """Track the AO in a static-camera video from one clicked seed point (alternative to Task 1 fusion).

    The AO colour is sampled at `seed` (x, y) in the first frame (Lab, median of a small patch). Each frame keeps the
    pixels within `tol` of that colour, cleans them with open/close, and keeps the connected component closest to the
    previous AO position (a gate of `gate` x the previous radius), so a similar-coloured patch elsewhere cannot steal
    the track. The visible-arc circle fit then gives the centre even if the frame edge cuts the AO.
    """

    def __init__(self, seed: tuple[float, float], tol: float = 28.0, gate: float = 1.5, l_weight: float = 0.5):
        self.seed, self.tol, self.gate, self.lw = seed, tol, gate, l_weight
        self.ref = None
        self.prev = None  # (x, y, r)

    def _lab(self, rgb):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= self.lw  # lightness counts less than chromaticity (shading on the sphere)
        return lab

    def __call__(self, rgb: np.ndarray) -> dict:
        lab = self._lab(cv2.GaussianBlur(rgb, (5, 5), 0))
        h, w = lab.shape[:2]
        if self.ref is None:
            x, y = int(self.seed[0]), int(self.seed[1])
            patch = lab[max(0, y - 7): y + 8, max(0, x - 7): x + 8].reshape(-1, 3)
            self.ref = np.median(patch, axis=0)
        mask = (np.linalg.norm(lab - self.ref, axis=2) < self.tol).astype(np.uint8)
        k = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        best, best_score = 0, -1.0
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 0.002 * h * w:
                continue
            if self.prev is not None and np.hypot(cents[i][0] - self.prev[0], cents[i][1] - self.prev[1]) > self.gate * self.prev[2]:
                continue
            seed_in = lbl[min(h - 1, int(self.seed[1])), min(w - 1, int(self.seed[0]))] == i if self.prev is None else False
            score = area + (1e9 if seed_in else 0)
            if score > best_score:
                best, best_score = i, score
        m = (lbl == best) if best else np.zeros_like(mask, bool)
        meas = measure_from_mask(m, {"decision": "seeded" if best else "lost"})
        cx, cy, src = best_centre(meas)
        r = outline_radius_px(meas)
        if best and np.isfinite(r) and src != "centroid":
            self.prev = (cx, cy, r)
        return meas
