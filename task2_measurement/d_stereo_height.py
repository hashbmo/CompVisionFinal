"""Task 2c (alternative): height of the AO's lowest point with an UPWARD-looking stereo pair on the floor.

Rig: two identical cameras on a levelled rail, optical axes parallel and vertical (pointing up), baseline B
(< 0.4 m is fine), placed roughly below the AO. Two sub-commands:

  calibrate   stereo calibration from simultaneous ChArUco pairs (7x5 squares, 30 mm squares, 15 mm markers,
              DICT_6X6_250). Writes stereo_calibration.npz (K1, d1, K2, d2, R, T, rotate, ...).
  measure     rectify -> segment the AO -> SGBM disparity -> metric 3D points of the AO surface -> sphere fit ->
              lowest point = sphere centre - R along "up" (= the rig's optical axis) -> height above the floor.

Examples (from the project folder):
    python -m task2_measurement.d_stereo_height calibrate --left-dir calib/left --right-dir calib/right \\
        --baseline-m 0.385                      # tape-measured baseline rescales T (checks the print scale too)
    python -m task2_measurement.d_stereo_height measure --calib results/task2/stereo_height/stereo_calibration.npz \\
        --left pairs/left --right pairs/right --cam-height 0.05 --zmin 4 --zmax 20 --laser 11.35

Estimates reported per pair (all are heights of the lowest point above the floor):
    free        sphere fitted to the 3D points with R unknown (uses the surface curvature);
    silhouette  R tied to the outline's angular size (sin(alpha) = R / distance-to-centre);
    given       R fixed to --radius (e.g. from Task 4a), if supplied.
The three should agree within the expected error; if they do not, look at the debug images first.
The lowest point (apex) is well determined even when R and the centre individually are not (they trade off against
each other), so trust the apex height more than the radius from the free fit.

Depth scales with f*B, so a 1 % calibration error is a 1 % height error (10 cm at 10 m). Calibrate with a large board
and many views, give --baseline-m, and use --ref (laser range to one textured feature) to check/fix the scale.

The AO's apparent motion between the two exposures corrupts the disparity (a sideways shift of dx metres at range
Z changes it by f*dx/Z px), so capture both frames at the same instant (e.g. cv2.VideoCapture.grab() on both
cameras, then retrieve()) and use many pairs: the median over pairs averages out the motion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .common import (DEFAULT_METHOD, RESULTS, ColourSeededTracker, best_centre, measure_frame, outline_radius_px,
                     save_rgb)

OUT = RESULTS / "stereo_height"
CHARUCO_SQUARES = (7, 5)  # squares across x down, as printed on the board
SQUARE_MM = 30.0
MARKER_RATIO = 0.5        # 15 mm marker / 30 mm square
ARUCO_DICT = cv2.aruco.DICT_6X6_250
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


# ----------------------------------------------------------------------------- io helpers
def load_rgb(path, rotate: int = 0) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise SystemExit(f"Cannot read {path}")
    if ROT[rotate] is not None:
        bgr = cv2.rotate(bgr, ROT[rotate])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def pair_files(left: str, right: str) -> list[tuple[Path, Path]]:
    """Two files, or two folders whose sorted image files pair up one to one."""
    lp, rp = Path(left), Path(right)
    if lp.is_dir() and rp.is_dir():
        ls = sorted(f for f in lp.iterdir() if f.suffix.lower() in IMG_EXT)
        rs = sorted(f for f in rp.iterdir() if f.suffix.lower() in IMG_EXT)
        if len(ls) != len(rs) or not ls:
            raise SystemExit(f"{lp} has {len(ls)} images but {rp} has {len(rs)}: they must pair up (same count, same order).")
        return list(zip(ls, rs))
    return [(lp, rp)]


# ----------------------------------------------------------------------------- calibration
def calibrate(a) -> None:
    pairs = pair_files(a.left_dir, a.right_dir)
    sq = a.square_mm / 1000.0  # metres, so T comes out in metres
    board = cv2.aruco.CharucoBoard(CHARUCO_SQUARES, sq, sq * MARKER_RATIO, cv2.aruco.getPredefinedDictionary(ARUCO_DICT))
    detector = cv2.aruco.CharucoDetector(board)
    obj, pl, pr, used, size = [], [], [], [], None
    for fl, fr in pairs:
        gl = cv2.cvtColor(load_rgb(fl, a.rotate), cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(load_rgb(fr, a.rotate), cv2.COLOR_RGB2GRAY)
        size = size or gl.shape[::-1]
        if gl.shape[::-1] != size or gr.shape[::-1] != size:
            print(f"{fl.name}: size differs - skipped")
            continue
        cl, idl = detector.detectBoard(gl)[:2]
        cr, idr = detector.detectBoard(gr)[:2]
        if cl is None or cr is None or len(cl) < 6 or len(cr) < 6:
            print(f"{fl.name}/{fr.name}: board not found (left {0 if cl is None else len(cl)} corners, "
                  f"right {0 if cr is None else len(cr)}) - skipped")
            continue
        idl, idr = idl.ravel(), idr.ravel()
        common = np.intersect1d(idl, idr)  # ChArUco allows partial views: keep corners seen by both cameras
        if len(common) < 6:
            print(f"{fl.name}/{fr.name}: only {len(common)} shared corners - skipped")
            continue
        il = np.array([np.where(idl == c)[0][0] for c in common])
        ir = np.array([np.where(idr == c)[0][0] for c in common])
        obj.append(board.getChessboardCorners()[common].reshape(-1, 1, 3).astype(np.float32))
        pl.append(cl[il].reshape(-1, 1, 2).astype(np.float32))
        pr.append(cr[ir].reshape(-1, 1, 2).astype(np.float32))
        used.append(fl.name)
    print(f"Board found in both cameras in {len(obj)} of {len(pairs)} pairs ({size[0]}x{size[1]} after rotation {a.rotate})")
    if len(obj) < 10:
        print("WARNING: fewer than 10 pairs. Capture 15-25 with the board at 1-4 m and tilted, covering the image corners.")
    if len(obj) < 3:
        raise SystemExit("Need at least 3 pairs.")

    def mono(path, pts):
        if path:
            d = np.load(path)
            return d["camera_matrix"].astype(np.float64), d["dist_coeffs"].astype(np.float64).ravel()
        rms, K, dist, _, _ = cv2.calibrateCamera(obj, pts, size, None, None, flags=cv2.CALIB_FIX_K3)
        print(f"  mono RMS {rms:.3f} px")
        return K, dist

    print("Left camera:")
    K1, d1 = mono(a.calib_left, pl)
    print("Right camera:")
    K2, d2 = mono(a.calib_right, pr)
    out = cv2.stereoCalibrate(obj, pl, pr, K1, d1, K2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC,
                              criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    rms, R, T = out[0], out[5], out[6]
    T = np.asarray(T, np.float64).reshape(3)
    B = float(np.linalg.norm(T))
    print(f"Stereo RMS {rms:.3f} px (aim < 0.5); baseline from the board {B * 1000:.1f} mm")
    if a.baseline_m:
        s = a.baseline_m / B
        print(f"Tape baseline {a.baseline_m * 1000:.1f} mm -> scale factor {s:.4f} applied to T. A factor far from 1 means "
              "the printed squares are not 30 mm (measure them) or the tape reading is not lens-centre to lens-centre.")
        T = T * s
        B = a.baseline_m
    R1, R2, P1, P2, Q = cv2.stereoRectify(K1, d1, K2, d2, size, R, T.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:5]
    horizontal = abs(P2[0, 3]) > abs(P2[1, 3])
    if not horizontal:
        print("\n!! The baseline lies along the image VERTICAL axis. Re-run calibrate with --rotate 90 "
              "(measure then rotates automatically).")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(a.out or OUT / "stereo_calibration.npz", K1=K1, d1=d1, K2=K2, d2=d2, R=R, T=T, image_size=size,
             rotate=a.rotate, rms=rms, baseline_m=B)
    print(f"Saved {a.out or OUT / 'stereo_calibration.npz'}")


# ----------------------------------------------------------------------------- stereo
class Rig:
    def __init__(self, path: str):
        d = np.load(path)
        self.size = tuple(int(v) for v in d["image_size"])
        if "D1" in d:  # file from the lab's stereo_calibration.py: T is in mm, images are not rotated
            self.rotate = 0
            K1, d1, K2, d2, R, T = (d[k] for k in ("K1", "D1", "K2", "D2", "R", "T"))
            T = T / 1000.0
        else:          # file from the calibrate command above
            self.rotate = int(d["rotate"])
            K1, d1, K2, d2, R, T = (d[k] for k in ("K1", "d1", "K2", "d2", "R", "T"))
        R1, R2, P1, P2, Q = cv2.stereoRectify(K1, d1, K2, d2, self.size, R, T.reshape(3, 1),
                                              flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:5]
        if abs(P2[0, 3]) <= abs(P2[1, 3]):
            raise SystemExit("Baseline is along the image vertical axis: recalibrate with --rotate 90.")
        self.flipped = P2[0, 3] > 0  # right camera on the left side: mirror both images to get positive disparities
        self.f, self.cx, self.cy = float(P1[0, 0]), float(P1[0, 2]), float(P1[1, 2])
        self.B = float(abs(P2[0, 3] / P2[0, 0]))
        self.m1 = cv2.initUndistortRectifyMap(K1, d1, R1, P1, self.size, cv2.CV_32FC1)
        self.m2 = cv2.initUndistortRectifyMap(K2, d2, R2, P2, self.size, cv2.CV_32FC1)

    def rectify(self, left_rgb, right_rgb):
        return (cv2.remap(left_rgb, *self.m1, cv2.INTER_LINEAR), cv2.remap(right_rgb, *self.m2, cv2.INTER_LINEAR))

    def disparity(self, Lrgb, Rrgb, zmin, zmax, block=7):
        """Sub-pixel SGBM disparity (float, NaN = invalid) in the rectified left image."""
        dmin = int(np.floor(self.f * self.B / zmax)) - 4
        dmax = int(np.ceil(self.f * self.B / zmin)) + 4
        num = max(16, int(np.ceil((dmax - dmin) / 16)) * 16)
        Lg, Rg = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (Lrgb, Rrgb))
        if self.flipped:
            Lg, Rg = Lg[:, ::-1].copy(), Rg[:, ::-1].copy()
        sg = cv2.StereoSGBM_create(minDisparity=dmin, numDisparities=num, blockSize=block, P1=8 * block ** 2,
                                   P2=32 * block ** 2, disp12MaxDiff=1, uniquenessRatio=8, speckleWindowSize=100,
                                   speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        raw = sg.compute(Lg, Rg).astype(np.float32)
        d = raw / 16.0
        d[raw <= (dmin - 1) * 16] = np.nan
        if self.flipped:
            d = d[:, ::-1].copy()
        return d, (dmin, dmin + num)

    def points(self, disp, mask):
        v, u = np.nonzero(mask & np.isfinite(disp) & (disp > 0.5))
        d = disp[v, u].astype(np.float64)
        Z = self.f * self.B / d
        return np.c_[(u - self.cx) * Z / self.f, (v - self.cy) * Z / self.f, Z], (u, v)


# ----------------------------------------------------------------------------- sphere fits
def fit_sphere_free(P: np.ndarray):
    """Algebraic least squares then Gauss-Newton on the geometric residual. Returns (c, R)."""
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c, R = sol[:3], np.sqrt(max(sol[3] + sol[:3] @ sol[:3], 1e-12))
    for _ in range(10):
        v = P - c
        r = np.linalg.norm(v, axis=1)
        J = np.c_[-v / r[:, None], -np.ones(len(P))]
        step = np.linalg.lstsq(J, -(r - R), rcond=None)[0]
        c, R = c + step[:3], R + step[3]
    return c, float(R)


def fit_sphere_tied(P: np.ndarray, c0: np.ndarray, R_fixed: float | None = None, s: float | None = None):
    """Centre only. Either R is fixed, or R = |c| * s (s = sin of the silhouette's angular radius)."""
    c = c0.astype(np.float64).copy()
    for _ in range(30):
        v = P - c
        r = np.linalg.norm(v, axis=1)
        if R_fixed is not None:
            res, J = r - R_fixed, -v / r[:, None]
        else:
            nc = np.linalg.norm(c)
            res, J = r - nc * s, -v / r[:, None] - s * c / nc
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        c = c + step
        if np.linalg.norm(step) < 1e-6:
            break
    R = R_fixed if R_fixed is not None else float(np.linalg.norm(c) * s)
    return c, float(R)


def robust(fit, P, thr_m: float = 0.15, rounds: int = 3):
    """Re-fit on inliers: |distance to the fitted sphere| < max(thr_m, 3 robust sigma)."""
    keep = np.ones(len(P), bool)
    for _ in range(rounds):
        c, R = fit(P[keep])
        res = np.abs(np.linalg.norm(P - c, axis=1) - R)
        sig = 1.4826 * np.median(res[keep])
        new = res < max(thr_m * 0.3, 3 * sig)
        if new.sum() < 50 or (new == keep).all():
            break
        keep = new
    return c, R, keep


# ----------------------------------------------------------------------------- measure
def measure(a) -> None:
    rig = Rig(a.calib)
    out = Path(a.out) if a.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    sigma_d = a.sigma_disp
    for k, (fl, fr) in enumerate(pair_files(a.left, a.right)):
        Lr, Rr = rig.rectify(load_rgb(fl, rig.rotate), load_rgb(fr, rig.rotate))
        disp, (d0, d1) = rig.disparity(Lr, Rr, a.zmin, a.zmax, a.block)
        m = ColourSeededTracker(a.seed)(Lr) if a.seed else measure_frame(Lr, a.method)
        cx_, cy_, src = best_centre(m)
        r_px = outline_radius_px(m)
        mask = m["_mask"].astype(np.uint8)
        er = max(3, int(0.03 * r_px)) if np.isfinite(r_px) else 5  # drop the rim: matches there are unreliable
        mask = cv2.erode(mask, np.ones((2 * er + 1, 2 * er + 1), np.uint8)) > 0
        P, (u, v) = rig.points(disp, mask)
        tag = f"{k:03d}_{fl.stem}"
        scale = a.depth_scale
        if a.ref:  # scale check: a textured feature whose range from the left lens you measured (laser)
            u0, v0, rng_ = int(a.ref[0]), int(a.ref[1]), a.ref[2]
            dmed = np.nanmedian(disp[max(0, v0 - 7): v0 + 8, max(0, u0 - 7): u0 + 8])
            if np.isfinite(dmed) and dmed > 0.5:
                z_meas = rig.f * rig.B / dmed
                z_true = rng_ * rig.f / np.sqrt((u0 - rig.cx) ** 2 + (v0 - rig.cy) ** 2 + rig.f ** 2)
                scale = z_true / z_meas
                print(f"{tag}: scale check: stereo depth {z_meas:.2f} m vs reference {z_true:.2f} m -> depth scale {scale:.4f}")
            else:
                print(f"{tag}: scale check failed (no disparity at the reference pixel)")
        P = P * scale
        # debug images
        side = np.hstack([Lr, Rr]).copy()
        for y in range(40, side.shape[0], 80):
            cv2.line(side, (0, y), (side.shape[1], y), (0, 255, 0), 1)
        save_rgb(out / f"{tag}_rectified.png", cv2.resize(side, None, fx=0.5, fy=0.5))
        dv = np.nan_to_num((disp - d0) / max(d1 - d0, 1), nan=0).clip(0, 1)
        dv = cv2.applyColorMap((dv * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dv[~np.isfinite(disp)] = 0
        save_rgb(out / f"{tag}_disparity.png", cv2.cvtColor(dv, cv2.COLOR_BGR2RGB))
        if len(P) < 300 or not np.isfinite(r_px):
            print(f"{tag}: only {len(P)} usable 3D points inside the AO (src={src}) - skipped; check the debug images, "
                  "--zmin/--zmax, --seed")
            continue
        zc = float(np.median(P[:, 2]))
        # (1) free sphere
        cf, Rf, inl = robust(fit_sphere_free, P)
        # (2) silhouette-tied radius: sin(alpha) = R / |c|, alpha = atan(r_px / f)
        s = float(np.sin(np.arctan(r_px / rig.f)))
        c0 = np.array([P[:, 0].mean(), P[:, 1].mean(), zc]) * 1.0
        c0 = c0 + (c0 / np.linalg.norm(c0)) * (s * np.linalg.norm(c0))
        cs, Rs, _ = robust(lambda Q: fit_sphere_tied(Q, c0, s=s), P)
        est = {"free": (cf, Rf), "silhouette": (cs, Rs)}
        if a.radius:
            cg, Rg, _ = robust(lambda Q: fit_sphere_tied(Q, c0, R_fixed=a.radius), P)
            est["given"] = (cg, Rg)
        row = {"pair": tag, "n_points": int(len(P)), "inlier_frac_free": float(inl.mean()), "median_range_m": zc,
               "silhouette_alpha_deg": float(np.degrees(np.arcsin(s)))}
        for name, (c, R) in est.items():
            row[f"{name}_R_m"] = R
            row[f"{name}_centre_xyz_m"] = [float(x) for x in c]
            row[f"{name}_lowest_height_m"] = float(a.cam_height + c[2] - R)
        rows.append(row)
        resid = np.abs(np.linalg.norm(P - cf, axis=1) - Rf)
        print(f"{tag}: {len(P)} pts, range {zc:.2f} m, rms fit residual {np.sqrt(np.mean(resid[inl] ** 2)) * 1000:.0f} mm | "
              + " | ".join(f"{n}: R {R:.2f} m, low {row[f'{n}_lowest_height_m']:.2f} m" for n, (c, R) in est.items()))
    if not rows:
        raise SystemExit("No pair produced a measurement.")
    print(f"\nSummary over {len(rows)} pair(s)  (camera height {a.cam_height:.2f} m):")
    summary = {}
    for name in ("free", "silhouette", "given"):
        vals = np.array([r[f"{name}_lowest_height_m"] for r in rows if f"{name}_lowest_height_m" in r])
        if not len(vals):
            continue
        Rs_ = np.array([r[f"{name}_R_m"] for r in rows])
        summary[name] = {"median_m": float(np.median(vals)), "std_m": float(vals.std()), "min_m": float(vals.min()),
                         "R_median_m": float(np.median(Rs_))}
        print(f"  {name:10s} lowest point {np.median(vals):.2f} m (std {vals.std():.2f}, min {vals.min():.2f}); R {np.median(Rs_):.2f} m")
    # lateral offset of the centre of the AO from the rig (tells you where the floor point under the AO is)
    cxyz = np.array([r["silhouette_centre_xyz_m"] for r in rows])
    print(f"  AO centre relative to the left camera: x {np.median(cxyz[:, 0]):+.2f} m (along baseline), "
          f"y {np.median(cxyz[:, 1]):+.2f} m (image down), height {np.median(cxyz[:, 2]) + a.cam_height:.2f} m above floor")
    z = np.median([r["median_range_m"] for r in rows])
    print(f"  Expected depth noise of ONE point at {z:.1f} m with {sigma_d} px disparity noise: "
          f"{z ** 2 * sigma_d / (rig.f * rig.B):.2f} m (f={rig.f:.0f} px, B={rig.B * 1000:.0f} mm); fits average this down.")
    if a.laser is not None:
        for name, s_ in summary.items():
            s_["error_vs_laser_m"] = s_["median_m"] - a.laser
        print("  Secondary sensor " + f"{a.laser:.2f} m -> " + ", ".join(f"{n} {s_['error_vs_laser_m']:+.2f} m" for n, s_ in summary.items()))
    (out / "stereo_height.json").write_text(json.dumps({"summary": summary, "pairs": rows}, indent=2) + "\n")
    print(f"Saved to {out} (check *_rectified.png: green lines must cross matching features at the same height)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="stereo calibration from chessboard pairs")
    c.add_argument("--left-dir", required=True)
    c.add_argument("--right-dir", required=True)
    c.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="Rotate all images first so the baseline is along the image x axis (90 if the rail is along image y).")
    c.add_argument("--square-mm", type=float, default=SQUARE_MM)
    c.add_argument("--baseline-m", type=float, help="Tape-measured lens-to-lens distance; rescales T.")
    c.add_argument("--calib-left", help="calibration_data.npz of the left camera from w3_calibration.py (optional)")
    c.add_argument("--calib-right", help="same for the right camera (optional)")
    c.add_argument("--out")
    m = sub.add_parser("measure", help="height of the AO's lowest point from upward-looking pairs")
    m.add_argument("--calib", required=True, help="stereo_calibration.npz")
    m.add_argument("--left", required=True, help="Left image or folder of left images.")
    m.add_argument("--right", required=True)
    m.add_argument("--cam-height", type=float, required=True, help="Height of the lenses above the floor (m).")
    m.add_argument("--zmin", type=float, default=3.0, help="Nearest expected distance to the AO surface (m).")
    m.add_argument("--zmax", type=float, default=30.0, help="Farthest expected distance (m).")
    m.add_argument("--radius", type=float, help="AO radius (m), e.g. from Task 4a: adds the 'given' estimate.")
    m.add_argument("--seed", type=float, nargs=2, metavar=("X", "Y"),
                   help="A pixel on the AO in the RECTIFIED left image: colour-seeded segmentation instead of fusion.")
    m.add_argument("--method", default=DEFAULT_METHOD)
    m.add_argument("--block", type=int, default=7, help="SGBM block size (odd).")
    m.add_argument("--depth-scale", type=float, default=1.0,
                   help="Multiply all depths by this (a single-number fix for a focal-length/baseline error).")
    m.add_argument("--ref", type=float, nargs=3, metavar=("U", "V", "RANGE_M"),
                   help="Scale check: pixel (U,V) of a textured feature in the RECTIFIED left image (see *_rectified.png) "
                        "and its laser range from the left lens in metres. Sets --depth-scale automatically. Use a feature "
                        "that is NOT the AO's lowest point, at a similar distance (ceiling beam, light fitting...).")
    m.add_argument("--sigma-disp", type=float, default=0.3)
    m.add_argument("--laser", type=float, help="Secondary-sensor height of the lowest point (m).")
    m.add_argument("--out", help=f"Folder for the results (default {OUT}).")
    a = p.parse_args(argv)
    calibrate(a) if a.cmd == "calibrate" else measure(a)


if __name__ == "__main__":
    main()