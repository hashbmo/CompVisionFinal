"""Task 2c experiment: correct the angle between the two cameras using the building in the background.

Example (from the project folder):
    .venv/bin/python -m task2_measurement.e_refine_angle "../Videos _And_Photos/Task2c_20261210/up" --last 60
    .venv/bin/python -m task2_measurement.e_simple_height "../Videos _And_Photos/Task2c_20261210/up" --last 60 \\
        --calibration results/task2/refine/calibration_2c_refined.npz --out results/task2/height_refined

Result on our photos: it made things worse (9.4 m instead of 19.4 m; the laser says 21.2 m), so the final
answer does not use it. Points on the building say very little about the left-right angle between the cameras.

Steps
  1. Average all the photos of each camera: the building does not move, so this removes noise.
  2. Match SIFT points of the building between left and right. The AO is hidden, so it stays
     independent of this step.
  3. RANSAC (essential matrix) throws away the wrong matches.
  4. Adjust the rotation R between the cameras until the remaining points lie on their epipolar
     lines. K, distortion and T stay as calibrated.

The laser reading is never used here, so it can still be used to check the result.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from task1_segmentation.methods import get_method

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "task2" / "refine"
RATIO = 0.75        # SIFT ratio test: keep a match only if it is clearly better than the second best
THRESHOLD = 1.0     # px, RANSAC: largest distance from the epipolar line
AO_MARGIN = 20      # px, also hide this much around the AO


def average_photo(paths) -> np.ndarray:
    total = sum(cv2.imread(str(p)).astype(np.float64) for p in paths)
    return (total / len(paths)).round().astype(np.uint8)


def background_points(photo_bgr):
    """SIFT points and descriptors outside the AO."""
    ao = get_method("fusion")(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2RGB)).mask.astype(np.uint8)
    hidden = cv2.dilate(ao, np.ones((2 * AO_MARGIN + 1, 2 * AO_MARGIN + 1), np.uint8))
    gray = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create().detectAndCompute(gray, (1 - hidden) * 255)


def match(left_bgr, right_bgr):
    """Matching background points: two (N, 2) arrays of pixels."""
    kl, dl = background_points(left_bgr)
    kr, dr = background_points(right_bgr)
    good = [a for a, b in cv2.BFMatcher().knnMatch(dl, dr, k=2) if a.distance < RATIO * b.distance]
    return np.array([kl[m.queryIdx].pt for m in good]), np.array([kr[m.trainIdx].pt for m in good])


def epipolar_error(R, T, left, right):
    """Distance of each point from its epipolar line (Sampson), in the units of the points."""
    t = T.ravel() / np.linalg.norm(T)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    E = tx @ R
    a = np.column_stack([left, np.ones(len(left))])
    b = np.column_stack([right, np.ones(len(right))])
    Ea, Eb = a @ E.T, b @ E
    return (b * Ea).sum(axis=1) / np.sqrt(Ea[:, 0]**2 + Ea[:, 1]**2 + Eb[:, 0]**2 + Eb[:, 1]**2)


def refine_rotation(R, T, left, right):
    """The rotation close to R that puts the points on their epipolar lines."""
    turn = lambda v: cv2.Rodrigues(v)[0] @ R
    result = least_squares(lambda v: 1000 * epipolar_error(turn(v), T, left, right), np.zeros(3), x_scale=1e-3)
    return turn(result.x), np.degrees(result.x)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--last", type=int, default=9999)
    p.add_argument("--calibration", type=Path, default=HERE.parent / "calibration" / "calibration_2c.npz")
    args = p.parse_args(argv)

    cal = dict(np.load(args.calibration))
    K1, D1, K2, D2, R, T = (cal[k] for k in ("K1", "D1", "K2", "D2", "R", "T"))
    f = (K1[0, 0] + K2[0, 0]) / 2

    # Step 1: average photo of each camera (B is the left one)
    left_paths = [q for q in sorted(args.folder.glob("[0-9][0-9][0-9][0-9]_B.png")) if int(q.stem[:4]) <= args.last]
    if not left_paths:
        raise SystemExit(f"No photos found in {args.folder}")
    left_photo = average_photo(left_paths)
    right_photo = average_photo([q.with_name(q.name.replace("_B", "_A")) for q in left_paths])

    # Step 2: matching points, as directions (pixels without distortion, focal length 1)
    left_px, right_px = match(left_photo, right_photo)
    left = cv2.undistortPoints(left_px.reshape(-1, 1, 2), K1, D1).reshape(-1, 2)
    right = cv2.undistortPoints(right_px.reshape(-1, 1, 2), K2, D2).reshape(-1, 2)

    # Step 3: RANSAC keeps the matches that agree with each other
    cv2.setRNGSeed(0)
    _, keep = cv2.findEssentialMat(left, right, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=THRESHOLD / f)
    keep = keep.ravel().astype(bool)
    print(f"Matches: {len(left)}, kept by RANSAC: {keep.sum()}")

    # Step 4: adjust the rotation
    new_R, change = refine_rotation(R, T, left[keep], right[keep])
    error = lambda rot: np.median(np.abs(epipolar_error(rot, T, left[keep], right[keep]))) * f
    print(f"Distance from the epipolar lines (median): {error(R):.2f} px before, {error(new_R):.2f} px after")
    print(f"Rotation changed by: {change.round(3)} degrees about x, y, z")

    # Save in the same form as the lab's calibration file, so height.py can read it
    size = tuple(int(v) for v in cal["image_size"])
    R1, R2, P1, P2, Q, roi_left, roi_right = cv2.stereoRectify(K1, D1, K2, D2, size, new_R, T, alpha=0)
    cal.update(R=new_R, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, roi_left=np.array(roi_left), roi_right=np.array(roi_right))
    cal.pop("E"), cal.pop("F")        # these belong to the old rotation
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "calibration_2c_refined.npz", **cal)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
