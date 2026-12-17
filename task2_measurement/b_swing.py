"""Task 2b: movement of the AO centre over time with a static camera.

Pipeline: video -> fusion per frame -> centre (ellipse centre, else mask centroid) -> reject bad frames
-> interpolate gaps -> trajectory plots + swing statistics (amplitude, noise floor, dominant period).

Examples (from the project folder):
    python -m task2_measurement.b_swing clip.mp4 --seed 300 40        # colour-seeded tracker, click the AO once
    python -m task2_measurement.b_swing clip.mp4 --stride 5 --start 0 --end 120
    python -m task2_measurement.b_swing clip.mp4 --calib calibration_data.npz --range-m 12.5
    python -m task2_measurement.b_swing clip.mp4 --reuse            # re-plot from results/task2/swing/<clip>_track.csv

--calib adds angular displacement in degrees (needs no scale). --range-m (distance camera -> AO, from 2c)
converts that to metres perpendicular to the line of sight. Camera MUST be static (tripod).
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .common import (DEFAULT_METHOD, RESULTS, ColourSeededTracker, best_centre, draw_centres, load_calibration,
                     measure_frame, outline_radius_px, save_rgb, undistort_points)

OUT = RESULTS / "swing"


def track_video(path: str, stride: int, start: float, end: float | None, width: int, method: str,
                seed: tuple[float, float] | None = None, tol: float = 28.0, name: str = "clip") -> list[dict]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(start * fps)
    last = total if end is None else min(total, int(end * fps))
    rows, t0 = [], time.perf_counter()
    tracker = None
    check_at = set(np.linspace(first, max(first, last - 1), 4).astype(int) // stride * stride + first % stride)
    for i in range(first, last, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s = width / rgb.shape[1] if width and rgb.shape[1] > width else 1.0
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else rgb
        if seed is not None and tracker is None:
            tracker = ColourSeededTracker((seed[0] * s, seed[1] * s), tol=tol)
        tic = time.perf_counter()
        m = tracker(small) if tracker else measure_frame(small, method)
        dt = time.perf_counter() - tic
        if i in check_at:  # eyeball a few frames: red = outline, yellow circle = arc fit
            save_rgb(OUT / f"{name}_check_f{i}.png", draw_centres(small, m))
        x, y, src = best_centre(m)
        rows.append({"frame": i, "t": i / fps, "x": x / s, "y": y / s, "source": src, "decision": m["decision"],
                     "area_frac": m["area_frac"], "r_px": outline_radius_px(m) / s,
                     "proc_s": dt, "width": rgb.shape[1], "height": rgb.shape[0]})
        if len(rows) % 20 == 0:
            print(f"  frame {i}/{last}  ({len(rows)} processed, {(time.perf_counter() - t0) / len(rows):.2f} s/frame)")
    cap.release()
    return rows


def clean(rows: list[dict], accept_any: bool, win: int = 9, k: float = 5.0, min_px: float = 3.0, r_tol: float = 0.15):
    """Mark good frames: shape branch won (unless accept_any) AND not an outlier versus a running median."""
    t = np.array([r["t"] for r in rows])
    x = np.array([r["x"] for r in rows], float)
    y = np.array([r["y"] for r in rows], float)
    good = np.isfinite(x) & np.isfinite(y)
    if not accept_any:
        good &= np.array([r["source"] in ("ellipse", "arc") for r in rows])
    # the AO's apparent radius hardly changes over a swing: frames far from the median radius are wrong detections
    rad = np.array([r["r_px"] for r in rows], float)
    if np.isfinite(rad[good]).sum() >= 5:
        good &= np.abs(rad / np.nanmedian(rad[good]) - 1) < r_tol
    for _ in range(2):  # two passes so a few bad frames do not drag the median
        idx = np.where(good)[0]
        if len(idx) < win:
            break
        for arr in (x, y):
            n_ = len(idx)  # symmetric window, shrunk at the ends so a ramp is not biased there
            med = np.array([np.median(arr[idx[j - min(win // 2, j, n_ - 1 - j): j + min(win // 2, j, n_ - 1 - j) + 1]])
                            for j in range(n_)])
            res = arr[idx] - med
            thr = max(min_px, k * 1.4826 * np.median(np.abs(res)))
            good[idx[np.abs(res) > thr]] = False
    return t, x, y, good


def fill(t, v, good):
    return np.interp(t, t[good], v[good])


def analyse(t, x, y, good, K=None, dist=None, range_m=None, frame_w=None) -> dict:
    xi, yi = fill(t, x, good), fill(t, y, good)
    dt = float(np.median(np.diff(t)))
    st = {"n_frames": int(len(t)), "n_good": int(good.sum()), "duration_s": float(t[-1] - t[0]), "sample_dt_s": dt,
          "x_mean_px": float(xi.mean()), "y_mean_px": float(yi.mean()),
          "x_std_px": float(xi.std()), "y_std_px": float(yi.std()),
          "x_p2p_px": float(np.ptp(xi)), "y_p2p_px": float(np.ptp(yi)),
          "max_dist_from_mean_px": float(np.hypot(xi - xi.mean(), yi - yi.mean()).max()),
          "path_length_px": float(np.hypot(np.diff(xi), np.diff(yi)).sum())}
    # noise floor: for white measurement noise, std of the 2nd difference is sqrt(6) * sigma
    st["jitter_sigma_px"] = float(np.hypot(np.std(np.diff(xi, 2)), np.std(np.diff(yi, 2))) / np.sqrt(6) / np.sqrt(2))
    # dominant swing axis (PCA) and its spectrum
    P = np.c_[xi - xi.mean(), yi - yi.mean()]
    u, s, vt = np.linalg.svd(P, full_matrices=False)
    main = P @ vt[0]
    st["swing_axis_angle_deg"] = float(np.degrees(np.arctan2(vt[0][1], vt[0][0])))
    st["main_axis_p2p_px"] = float(np.ptp(main))
    w = np.hanning(len(main))
    n = max(len(main) * 8, 4096)  # zero-pad for a finer frequency grid (not extra resolution)
    spec = np.abs(np.fft.rfft((main - main.mean()) * w, n))
    freq = np.fft.rfftfreq(n, dt)
    ok = freq > 0.5 / max(st["duration_s"], 1e-9)  # ignore the DC / drift bins
    k = np.argmax(np.where(ok, spec, 0))
    st["dominant_freq_hz"], st["dominant_period_s"] = float(freq[k]), float(1 / freq[k]) if freq[k] > 0 else float("nan")
    st["_freq"], st["_spec"], st["_main"] = freq, spec, main
    if K is not None:
        pts = undistort_points(np.c_[xi, yi], K, dist)
        a = (pts[:, 0] - K[0, 2]) / K[0, 0]
        b = (pts[:, 1] - K[1, 2]) / K[1, 1]
        ang_x, ang_y = np.degrees(np.arctan(a - a.mean())), np.degrees(np.arctan(b - b.mean()))
        st["x_p2p_deg"], st["y_p2p_deg"] = float(np.ptp(ang_x)), float(np.ptp(ang_y))
        if range_m:
            st["x_p2p_m"] = float(range_m * np.tan(np.radians(st["x_p2p_deg"])))
            st["y_p2p_m"] = float(range_m * np.tan(np.radians(st["y_p2p_deg"])))
            st["metres_per_px_at_ao"] = float(range_m / K[0, 0])
    return st


def plot(name: str, t, x, y, good, st, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    xi, yi = fill(t, x, good), fill(t, y, good)
    for a, v, lab in ((ax[0, 0], x, "x (px)"), (ax[0, 1], y, "y (px)")):
        vi = xi if lab.startswith("x") else yi
        a.plot(t[~good], v[~good], "rx", ms=4, label="rejected")
        a.plot(t, vi, "-", lw=1, label="centre")
        a.set_xlabel("time (s)")
        a.set_ylabel(lab)
        a.legend()
        a.grid(alpha=0.3)
    sc = ax[1, 0].scatter(xi, yi, c=t, s=8, cmap="viridis")
    ax[1, 0].plot(xi, yi, "-", lw=0.4, c="gray")
    ax[1, 0].invert_yaxis()
    ax[1, 0].set_aspect("equal")
    ax[1, 0].set_xlabel("x (px)")
    ax[1, 0].set_ylabel("y (px)")
    ax[1, 0].set_title("Trajectory (colour = time)")
    fig.colorbar(sc, ax=ax[1, 0], label="time (s)")
    f, s = st["_freq"], st["_spec"]
    ax[1, 1].plot(f, s / s.max())
    ax[1, 1].axvline(st["dominant_freq_hz"], c="r", ls="--", label=f"{st['dominant_freq_hz']:.3f} Hz ({st['dominant_period_s']:.1f} s)")
    ax[1, 1].set_xlim(0, min(f.max(), 3 / max(st["dominant_freq_hz"], 1e-3), 2.0))
    ax[1, 1].set_xlabel("frequency (Hz)")
    ax[1, 1].set_ylabel("normalised amplitude")
    ax[1, 1].set_title("Spectrum along main swing axis")
    ax[1, 1].legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--method", default=DEFAULT_METHOD)
    p.add_argument("--seed", type=float, nargs=2, metavar=("X", "Y"),
                   help="Pixel (full-res) on the AO in the first processed frame: use the colour-seeded tracker "
                        "instead of Task 1 fusion (more robust for a static camera).")
    p.add_argument("--tol", type=float, default=28.0, help="Colour tolerance for --seed (Lab distance).")
    p.add_argument("--stride", type=int, default=5, help="Process every Nth frame.")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--width", type=int, default=640, help="Downscale frames to this width before segmenting (0 = no).")
    p.add_argument("--accept-any", action="store_true", help="Also keep frames where only the mask centroid is available.")
    p.add_argument("--calib", help="calibration_data.npz from w3_calibration.py (adds degrees).")
    p.add_argument("--range-m", type=float, help="Camera-to-AO distance in metres (adds metres).")
    p.add_argument("--reuse", action="store_true", help="Skip segmentation, reuse the saved CSV.")
    a = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    name = Path(a.video).stem
    csv_path = OUT / f"{name}_track.csv"
    if a.reuse and csv_path.is_file():
        with open(csv_path) as f:
            rows = [{k: (float(v) if k not in ("source", "decision") else v) for k, v in r.items()} for r in csv.DictReader(f)]
    else:
        rows = track_video(a.video, a.stride, a.start, a.end, a.width, a.method, a.seed, a.tol, name)
        if not rows:
            raise SystemExit("No frames processed.")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    K = dist = None
    if a.calib:
        K, dist = load_calibration(a.calib, (int(rows[0]["width"]), int(rows[0]["height"])))
    t, x, y, good = clean(rows, a.accept_any)
    if good.sum() < 10:
        raise SystemExit(f"Only {good.sum()} usable frames. Try --accept-any, check the overlay of a few frames "
                         "with task2_measurement.a_centre, or lower --stride.")
    st = analyse(t, x, y, good, K, dist, a.range_m)
    plot(name, t, x, y, good, st, OUT / f"{name}_swing.png")
    proc = np.array([r["proc_s"] for r in rows], float)
    print(f"\n{name}: {st['n_good']}/{st['n_frames']} usable frames over {st['duration_s']:.1f} s (dt {st['sample_dt_s']:.3f} s)")
    print(f"  centre mean ({st['x_mean_px']:.1f}, {st['y_mean_px']:.1f}) px; std ({st['x_std_px']:.2f}, {st['y_std_px']:.2f}) px")
    print(f"  peak-to-peak x {st['x_p2p_px']:.1f} px, y {st['y_p2p_px']:.1f} px; main axis {st['main_axis_p2p_px']:.1f} px "
          f"at {st['swing_axis_angle_deg']:.0f} deg")
    print(f"  measurement jitter (noise floor) ~ {st['jitter_sigma_px']:.2f} px  -> swing is "
          f"{'above' if st['main_axis_p2p_px'] > 6 * st['jitter_sigma_px'] else 'NOT clearly above'} the noise")
    print(f"  dominant swing frequency {st['dominant_freq_hz']:.3f} Hz (period {st['dominant_period_s']:.1f} s)")
    if "x_p2p_deg" in st:
        print(f"  angular peak-to-peak: x {st['x_p2p_deg']:.3f} deg, y {st['y_p2p_deg']:.3f} deg")
    if "x_p2p_m" in st:
        print(f"  at {a.range_m} m: x {st['x_p2p_m']:.3f} m, y {st['y_p2p_m']:.3f} m ({st['metres_per_px_at_ao']*1000:.1f} mm/px)")
    print(f"  CHECK the saved {name}_check_f*.png frames in {OUT} before trusting these numbers.")
    print(f"  segmentation time per frame: median {np.median(proc):.2f} s, mean {proc.mean():.2f} s")
    import json
    (OUT / f"{name}_stats.json").write_text(json.dumps({k: v for k, v in st.items() if not k.startswith("_")}, indent=2))
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
