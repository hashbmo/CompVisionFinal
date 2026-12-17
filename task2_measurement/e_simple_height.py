"""Task 2c (simple version): height of the AO's lowest point above the ground, from pairs of stereo photos.

Uses one point per photo, the AO's centre. See d_stereo_height.py for the version that uses the whole surface.

Example (from the project folder):
    .venv/bin/python -m task2_measurement.e_simple_height "../Videos _And_Photos/Task2c_20261210/up" --last 60

The folder holds pairs 0001_A.png / 0001_B.png, taken with both cameras on the floor looking up.
Camera B is the left one. Results go to results/task2/simple_height/.

Steps for each pair
  1. Find the AO's centre in both photos (Task 2a).
  2. Rectify: use the calibration to move both centres to where two perfectly parallel cameras
     would see them.
  3. Disparity d = x_left - x_right, then depth Z = f * B / d.
  4. Radius = distance * sin(alpha), where alpha is half the angle the AO fills in the photo.
  5. Height of the lowest point = lens height + Z - radius.
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task1_segmentation.data import load_image

from .common import RESULTS, measure_frame

HERE = Path(__file__).resolve().parent
OUT = RESULTS / "simple_height"  # default, change with --out
LENS_HEIGHT = 0.057  # m, lens above the floor (measured with a caliper)
LASER = 21.193       # m, laser rangefinder on the floor, mean of 21.192, 21.196, 21.196, 21.188; only for comparison
MAX_ROW_DIFFERENCE = 5  # px, after rectification both centres should be on the same row


def find_centre(image_rgb):
    """The AO's centre (Task 2a): centroid of the mask. Returns cx, cy, mask."""
    m = measure_frame(image_rgb)
    if not m["found"]:
        raise ValueError("no AO found")
    return m["centroid_x"], m["centroid_y"], m["_mask"]


def rectify(point, K, D, R, P):
    """Where a pixel of the real photo would be in the rectified (parallel) camera."""
    pixel = np.array([[point]], dtype=np.float64)
    return cv2.undistortPoints(pixel, K, D, R=R, P=P).ravel()


def measure(left_rgb, right_rgb, cal) -> dict:
    """Measure the AO from one pair of photos. Lengths in metres."""
    # Step 1: centre of the AO in both photos
    lx, ly, left_mask = find_centre(left_rgb)
    rx, ry, _ = find_centre(right_rgb)

    # Step 2: rectify both centres
    left = rectify((lx, ly), cal["K1"], cal["D1"], cal["R1"], cal["P1"])
    right = rectify((rx, ry), cal["K2"], cal["D2"], cal["R2"], cal["P2"])

    # Step 3: depth of the centre
    f = cal["P1"][0, 0]                        # focal length, pixels
    B = np.linalg.norm(cal["T"]) / 1000        # baseline, mm -> m
    d = left[0] - right[0]                     # disparity, pixels
    if d <= 0 or abs(left[1] - right[1]) > MAX_ROW_DIFFERENCE:
        raise ValueError("the two centres do not line up: are the photos swapped, or from another calibration?")
    Z = f * B / d

    # Step 4: radius of the AO. Straight-line distance to the centre, then R = L * sin(alpha)
    x = (left[0] - cal["P1"][0, 2]) / f
    y = (left[1] - cal["P1"][1, 2]) / f
    L = Z * np.sqrt(1 + x ** 2 + y ** 2)
    radius_px = np.sqrt(left_mask.sum() / np.pi)      # circle with the same area as the mask
    alpha = np.arctan(radius_px / cal["K1"][0, 0])
    radius = L * np.sin(alpha)

    # Step 5: height of the lowest point
    return {"disparity_px": d, "row_difference_px": left[1] - right[1], "Z_m": Z,
            "radius_m": radius, "height_m": LENS_HEIGHT + Z - radius}


def plot(rows, height, path):
    """Height from every pair, with the median and the laser reading."""
    plt.figure(figsize=(7, 4))
    plt.plot([r["pair"] for r in rows], [r["height_m"] for r in rows], "o", ms=4, label="Each stereo pair")
    plt.axhline(height, color="C0", label=f"Stereo median: {height:.1f} m")
    plt.axhline(LASER, color="C3", ls="--", label=f"Laser: {LASER:.1f} m")
    plt.xlabel("Pair number")
    plt.ylabel("Height of lowest point (m)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="Folder with 0001_A.png, 0001_B.png, ...")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=9999)
    p.add_argument("--calibration", type=Path, default=HERE.parent / "calibration" / "calibration_2c.npz")
    p.add_argument("--out", type=Path, default=OUT, help="Folder for the results.")
    args = p.parse_args(argv)

    cal = np.load(args.calibration)
    pairs = [(int(b.stem[:4]), b, b.with_name(b.name.replace("_B", "_A")))
             for b in sorted(args.folder.glob("[0-9][0-9][0-9][0-9]_B.png"))]
    pairs = [x for x in pairs if args.first <= x[0] <= args.last and x[2].exists()]
    if not pairs:
        raise SystemExit(f"No photo pairs found in {args.folder}")

    rows = []
    for n, left_path, right_path in pairs:
        left, right = load_image(left_path), load_image(right_path)
        size = tuple(int(v) for v in cal["image_size"])
        if left.shape[1::-1] != size or right.shape[1::-1] != size:
            raise SystemExit(f"Pair {n}: photos must be {size}, the size used for the calibration")
        try:
            row = {"pair": n, **measure(left, right, cal)}
        except ValueError as error:
            print(f"pair {n}: skipped ({error})")
            continue
        rows.append(row)
        print(f"pair {n}: d = {row['disparity_px']:.2f} px, Z = {row['Z_m']:.2f} m, "
              f"radius = {row['radius_m']:.2f} m, height = {row['height_m']:.2f} m")
    if not rows:
        raise SystemExit("No pair could be measured")

    # Result: the median, so that a few bad pairs do not matter
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "pair"}
    spread = float(np.std([r["height_m"] for r in rows]))
    height = med["height_m"]

    # How much would one pixel of error in the disparity change the height?
    d, scale = med["disparity_px"], height - LENS_HEIGHT     # height is proportional to 1 / d
    low, high = (LENS_HEIGHT + scale * d / (d + e) for e in (1, -1))

    print(f"\nPairs used:                {len(rows)} of {len(pairs)}")
    print(f"Disparity:                 {d:.2f} px")
    print(f"Row difference:            {med['row_difference_px']:.2f} px (0 if the calibration were perfect)")
    print(f"Distance Z to the centre:  {med['Z_m']:.2f} m")
    print(f"Diameter:                  {2 * med['radius_m']:.2f} m")
    print(f"Height of lowest point:    {height:.2f} m (pairs vary by {spread:.2f} m)")
    print(f"If d were off by 1 pixel:  {low:.1f} to {high:.1f} m")
    print(f"Laser:                     {LASER:.1f} m, stereo differs by {100 * (height - LASER) / LASER:+.1f} %")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "height.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, height, args.out / "height.png")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
