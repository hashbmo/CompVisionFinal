"""Task 2c: height of the AO's lowest point above the floor, and the floor point under it (projection point).

Two-station elevation-angle method (single calibrated camera, no calibration board in the scene):

    far station F ---- L ----> near station N ------> P (floor point under the AO centre)

 1. At each station, segment the AO (Task 1 fusion) and take the centre of its fitted outline.
 2. Undistort with the w3_calibration.py result (K, dist).
 3. Find "up" in the camera frame from the vertical vanishing point of building edges (or use --pitch-* from an
    inclinometer). Elevation angle theta of the AO centre ray above the horizontal = asin(ray . up).
 4. d_n = (h_f - h_n + L tan(theta_f)) / (tan(theta_n) - tan(theta_f)),   z_centre = h_n + d_n tan(theta_n)
    (d_n, d_f = d_n + L are the horizontal distances from the stations to P; h = lens height above the floor.)
 5. R from the angular size of the outline (or --radius); lowest point = z_centre - R.
 6. Optional: compare with a laser/LiDAR measurement (--laser), and Monte-Carlo the uncertainty from the angle errors.

Examples:
    python -m task2_measurement.c_height --calib calibration_data.npz --far far1.png far2.png --near near1.png \\
        --L 4.0 --h-far 1.20 --h-near 1.20 --laser 11.35
    python -m task2_measurement.c_height --calib calibration_data.npz --far far.mp4 --near near.mp4 --L 4 --h-far 1.2 \\
        --pitch-far 48 --pitch-near 62          # inclinometer instead of vanishing point
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .common import DEFAULT_METHOD, RESULTS, ColourSeededTracker, best_centre, draw_centres, load_calibration, measure_frame, outline_radius_px, sample_inputs, save_rgb, undistort_points

OUT = RESULTS / "height"


# ----------------------------------------------------------------------------- geometry
def up_from_vertical_lines(rgb: np.ndarray, K: np.ndarray, dist: np.ndarray, exclude: np.ndarray | None = None,
                           max_dev_deg: float = 30.0, inlier_deg: float = 1.0, iters: int = 1500, seed: int = 0,
                           max_roll_deg: float = 15.0):
    """Estimate the world-vertical direction in camera coordinates from near-vertical image lines.

    Every image line with endpoint rays r1, r2 spans a plane with normal N = r1 x r2 that contains the camera
    centre. A world-vertical line has its direction v in that plane, so N . v = 0 for all vertical lines: v is
    the null vector of the stacked normals (RANSAC, then weighted SVD). Working with directions instead of the
    vanishing-point pixel also copes with a (near) level camera, where the vanishing point is at infinity.
    Returns (up (3,), info dict, segments used (M,4)).
    """
    h, w = rgb.shape[:2]
    und = cv2.undistort(rgb, K, dist)  # same K: straight lines stay straight
    valid = cv2.undistort(np.full((h, w), 255, np.uint8), K, dist)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0
    gray = cv2.GaussianBlur(cv2.cvtColor(und, cv2.COLOR_RGB2GRAY), (5, 5), 1.2)
    edges = cv2.Canny(gray, 40, 120)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=50, minLineLength=int(0.10 * h), maxLineGap=8)
    if segs is None:
        raise RuntimeError("no line segments found")
    segs = np.asarray(segs, float).reshape(-1, 4)  # (N,1,4) in OpenCV 4, (N,4) in 5
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    dev = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))  # 0 = perfectly vertical in the image
    keep = dev < max_dev_deg
    ex = exclude if exclude is not None else np.zeros((h, w), bool)
    ex = cv2.dilate(ex.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    for i in np.where(keep)[0]:
        for px, py in ((segs[i, 0], segs[i, 1]), (segs[i, 2], segs[i, 3]), ((segs[i, 0] + segs[i, 2]) / 2, (segs[i, 1] + segs[i, 3]) / 2)):
            xi, yi = int(np.clip(px, 0, w - 1)), int(np.clip(py, 0, h - 1))
            if ex[yi, xi] or not valid[yi, xi]:
                keep[i] = False
                break
    segs = segs[keep]
    # de-duplicate: many short Hough pieces / stacked parallel edges (stairs, grilles) must not outvote real
    # building edges. Keep the longest, drop later segments lying on (or within 5 px of) an already kept line.
    if len(segs):
        order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
        kept = []
        for i in order:
            x1, y1, x2, y2 = segs[i]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ang = np.arctan2(y2 - y1, x2 - x1)
            dup = False
            for j in kept:
                a1, b1, a2, b2 = segs[j]
                la = np.arctan2(b2 - b1, a2 - a1)
                dang = abs((ang - la + np.pi / 2) % np.pi - np.pi / 2)
                nx, ny = -(b2 - b1), a2 - a1
                dist_ = abs((mx - a1) * nx + (my - b1) * ny) / np.hypot(nx, ny)
                if dang < np.radians(3) and dist_ < 5:
                    dup = True
                    break
            if not dup:
                kept.append(i)
        segs = segs[kept]
    if len(segs) < 5:
        raise RuntimeError(f"only {len(segs)} usable vertical-ish lines")
    Kinv = np.linalg.inv(K)
    r1 = (Kinv @ np.c_[segs[:, 0], segs[:, 1], np.ones(len(segs))].T).T
    r2 = (Kinv @ np.c_[segs[:, 2], segs[:, 3], np.ones(len(segs))].T).T
    N = np.cross(r1, r2)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    wgt = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    rng = np.random.default_rng(seed)
    thr = np.sin(np.radians(inlier_deg))
    best, best_score = None, -1.0
    for _ in range(iters):
        i, j = rng.choice(len(N), 2, replace=False, p=wgt / wgt.sum())
        v = np.cross(N[i], N[j])
        if np.linalg.norm(v) < 1e-6:
            continue
        v /= np.linalg.norm(v)
        if v[1] > 0:
            v = -v
        # a tripod camera has small roll; this rejects spurious directions (stair edges, sloped walls)
        if abs(np.degrees(np.arctan2(v[0], -v[1]))) > max_roll_deg or v[2] < 0:
            continue
        inl = np.abs(N @ v) < thr
        score = wgt[inl].sum()
        if score > best_score:
            best, best_score, best_inl = v, score, inl
    if best is None or best_inl.sum() < 4:
        raise RuntimeError("no consistent vertical direction (try --pitch-far/--pitch-near from an inclinometer)")
    A = N[best_inl] * wgt[best_inl, None]
    v = np.linalg.svd(A, full_matrices=False)[2][-1]
    if v[1] > 0:  # camera y points down, so "up" has negative y
        v = -v
    res = np.degrees(np.arcsin(np.clip(np.abs(N[best_inl] @ v), 0, 1)))
    info = {"n_lines": int(len(segs)), "n_inliers": int(best_inl.sum()), "inlier_rms_deg": float(np.sqrt(np.mean(res ** 2))),
            "pitch_deg": float(np.degrees(np.arcsin(np.clip(v[2], -1, 1)))),
            "roll_deg": float(np.degrees(np.arctan2(v[0], -v[1])))}
    used = segs[best_inl]
    return v / np.linalg.norm(v), info, used


def up_from_pitch(pitch_deg: float) -> np.ndarray:
    """Up vector for a camera pitched up by `pitch_deg` with zero roll (x right, y down, z forward)."""
    p = np.radians(pitch_deg)
    return np.array([0.0, -np.cos(p), np.sin(p)])


def elevation_rad(centre_px, K: np.ndarray, dist: np.ndarray, up: np.ndarray) -> float:
    """Elevation above the horizontal of the ray through a (distorted) pixel."""
    u, v = undistort_points([centre_px], K, dist)[0]
    ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
    ray /= np.linalg.norm(ray)
    return float(np.arcsin(np.clip(ray @ up, -1, 1)))


def solve_two_station(theta_f, theta_n, L, h_f, h_n):
    """Returns (z_centre above floor, d_far, d_near). Angles in radians."""
    den = np.tan(theta_n) - np.tan(theta_f)
    d_n = (h_f - h_n + L * np.tan(theta_f)) / den
    return h_n + d_n * np.tan(theta_n), d_n + L, d_n


def radius_from_outline(r_px, K, theta, z_centre, h_lens):
    """Sphere radius from the outline's angular size: R = rho * sin(alpha), rho = slant range to the centre.
    r_px = apparent radius in pixels (visible-arc circle fit, perpendicular to the viewing direction, so no
    perspective stretching). Approximate: ignores lens distortion at the AO's edge and any residual segmentation bias."""
    alpha = np.arctan(r_px / np.sqrt(K[0, 0] * K[1, 1]))
    rho = (z_centre - h_lens) / np.sin(theta)
    return float(rho * np.sin(alpha))


# ----------------------------------------------------------------------------- station processing
def process_station(label: str, paths: list[str], K, dist, n_video_frames: int, pitch: float | None, method: str,
                    seed=None):
    thetas, ups, ells, items = [], [], [], []
    for path in paths:
        for name, rgb in sample_inputs(path, n_video_frames):
            if K is None:
                raise SystemExit("internal: K missing")
            m = ColourSeededTracker(seed)(rgb) if seed else measure_frame(rgb, method)
            cx, cy, src = best_centre(m)
            if not np.isfinite(cx):
                print(f"  {label}/{name}: AO not found - skipped")
                continue
            if src == "centroid":
                print(f"  {label}/{name}: WARNING only the mask centroid is available (biased if the AO is cut off) - skipped")
                continue
            if src == "arc" and np.isfinite(m["ellipse_x"]):
                print(f"  {label}/{name}: ellipse disagreed with the visible-arc fit, using the arc-fit centre")
            try:
                if pitch is None:
                    up, info, used = up_from_vertical_lines(rgb, K, dist, exclude=m["_mask"])
                else:
                    up, info, used = up_from_pitch(pitch), {"pitch_deg": pitch, "from": "inclinometer"}, np.zeros((0, 4))
            except RuntimeError as e:
                print(f"  {label}/{name}: vertical direction failed ({e}) - skipped")
                continue
            th = elevation_rad((cx, cy), K, dist, up)
            thetas.append(th)
            ups.append(up)
            ells.append(outline_radius_px(m))
            dbg = draw_centres(rgb, m)
            for x1, y1, x2, y2 in used:
                cv2.line(dbg, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            save_rgb(OUT / f"{label}_{name}_debug.png", dbg)
            extra = (f", {info['n_inliers']}/{info['n_lines']} lines, rms {info['inlier_rms_deg']:.2f} deg, "
                     f"roll {info['roll_deg']:.1f}" if "n_inliers" in info else "")
            print(f"  {label}/{name}: elevation {np.degrees(th):.2f} deg, pitch {info['pitch_deg']:.1f} deg{extra}")
            items.append(name)
    if not thetas:
        raise SystemExit(f"No usable frame at the {label} station.")
    th = np.array(thetas)
    return {"theta": float(np.median(th)), "theta_spread_deg": float(np.degrees(th.std())), "n": len(th),
            "r_px": float(np.median(ells)) if ells else float("nan")}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", required=True, help="calibration_data.npz from w3_calibration.py")
    p.add_argument("--far", nargs="+", required=True, help="Images and/or videos from the far station.")
    p.add_argument("--near", nargs="+", required=True, help="Images and/or videos from the near station.")
    p.add_argument("--L", type=float, required=True, help="Horizontal distance between the two lens positions (m).")
    p.add_argument("--h-far", type=float, required=True, help="Lens height above the floor at the far station (m).")
    p.add_argument("--h-near", type=float, help="Lens height at the near station (m). Default: same as --h-far.")
    p.add_argument("--radius", type=float, help="AO radius in metres (default: estimated from the outline).")
    p.add_argument("--pitch-far", type=float, help="Camera pitch above horizontal (deg) from an inclinometer.")
    p.add_argument("--pitch-near", type=float)
    p.add_argument("--seed-far", type=float, nargs=2, metavar=("X", "Y"),
                   help="Pixel on the AO (far station): use the colour-seeded segmentation instead of fusion.")
    p.add_argument("--seed-near", type=float, nargs=2, metavar=("X", "Y"))
    p.add_argument("--laser", type=float, help="Secondary-sensor height of the lowest point above the floor (m).")
    p.add_argument("--sigma-deg", type=float, default=0.2, help="Assumed 1-sigma error of each elevation angle for the Monte Carlo.")
    p.add_argument("--sigma-L", type=float, default=0.02)
    p.add_argument("--video-frames", type=int, default=5, help="Frames sampled from each video.")
    p.add_argument("--method", default=DEFAULT_METHOD)
    a = p.parse_args(argv)
    h_n = a.h_near if a.h_near is not None else a.h_far

    OUT.mkdir(parents=True, exist_ok=True)
    first = next(sample_inputs(a.far[0], 1))[1]
    K, dist = load_calibration(a.calib, (first.shape[1], first.shape[0]))
    print(f"K: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    print("Far station:")
    F = process_station("far", a.far, K, dist, a.video_frames, a.pitch_far, a.method, a.seed_far)
    print("Near station:")
    N = process_station("near", a.near, K, dist, a.video_frames, a.pitch_near, a.method, a.seed_near)
    if N["theta"] <= F["theta"]:
        raise SystemExit(f"Near elevation ({np.degrees(N['theta']):.1f}) must exceed far elevation "
                         f"({np.degrees(F['theta']):.1f}). Swapped stations, or the AO is not between the camera line?")

    z, d_f, d_n = solve_two_station(F["theta"], N["theta"], a.L, a.h_far, h_n)
    # radius
    if a.radius is not None:
        R, R_src = a.radius, "given"
    else:
        Rs = [radius_from_outline(s["r_px"], K, s["theta"], z, h) for s, h in ((F, a.h_far), (N, h_n)) if np.isfinite(s["r_px"])]
        if not Rs:
            raise SystemExit("No outline fit available to estimate R: pass --radius.")
        R, R_src = float(np.mean(Rs)), f"from outline (far/near: {', '.join(f'{r:.2f}' for r in Rs)} m)"
    low = z - R
    # Monte Carlo on the angle / baseline errors
    rng = np.random.default_rng(1)
    s = np.radians(a.sigma_deg)
    zs = []
    for _ in range(4000):
        zz, _, _ = solve_two_station(F["theta"] + rng.normal(0, s), N["theta"] + rng.normal(0, s),
                                     a.L + rng.normal(0, a.sigma_L), a.h_far + rng.normal(0, 0.01), h_n + rng.normal(0, 0.01))
        zs.append(zz)
    sd = float(np.std(zs))
    res = {"theta_far_deg": float(np.degrees(F["theta"])), "theta_near_deg": float(np.degrees(N["theta"])),
           "centre_height_m": float(z), "radius_m": R, "lowest_point_height_m": float(low), "sigma_m": sd,
           "dist_far_to_P_m": float(d_f), "dist_near_to_P_m": float(d_n), "radius_source": R_src,
           "frames_far": F["n"], "frames_near": N["n"], "theta_spread_far_deg": F["theta_spread_deg"],
           "theta_spread_near_deg": N["theta_spread_deg"]}
    print(f"\nElevation: far {res['theta_far_deg']:.2f} deg, near {res['theta_near_deg']:.2f} deg")
    print(f"Centre height {z:.2f} m (+/- {sd:.2f} m from {a.sigma_deg} deg angle errors)")
    print(f"Radius {R:.2f} m ({R_src})")
    print(f"LOWEST POINT height above floor: {low:.2f} m")
    print(f"Floor point P is {d_n:.2f} m beyond the near station along the line of sight ({d_f:.2f} m from the far station)")
    if a.laser is not None:
        res["laser_m"], res["error_m"] = a.laser, float(low - a.laser)
        print(f"Secondary sensor {a.laser:.2f} m -> error {low - a.laser:+.2f} m ({100 * (low - a.laser) / a.laser:+.1f} %)")
    (OUT / "height.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved to {OUT} (debug images show the vertical lines used and the AO centre)")


if __name__ == "__main__":
    main()
