# Task 2 — centre, swing and height of the AO

Run everything from the project folder (the one containing `task1_segmentation/`). Needs `calibration_data.npz`
from `w3_calibration.py` (pass `--calib PATH`, or leave it in the project folder). Calibrate in the same
orientation (portrait) and focus setting you shoot in.

| Part | Command |
|---|---|
| 2a centre | `python -m task2_measurement.a_centre photo.png` · `python -m task2_measurement.a_centre --dataset-eval --limit 60` |
| 2b swing | `python -m task2_measurement.b_swing clip.mp4 --seed X Y --calib calibration_data.npz --range-m D` |
| 2c height | `python -m task2_measurement.c_height --calib calibration_data.npz --far F1.png F2.png --near N1.png --L 4 --h-far 1.2 --laser 11.35` |
| 2c stereo, whole surface | `python -m task2_measurement.d_stereo_height measure --calib calibration/calibration_2c.npz --left LEFT --right RIGHT --cam-height 0.057 --zmin 12 --zmax 40 --laser 21.193` |
| 2c stereo, simple | `python -m task2_measurement.e_simple_height FOLDER --last 60` (photos named `0001_A.png` / `0001_B.png`; B is the left camera) |

`calibration/` holds the stereo capture script, the lab's calibration code and our result `calibration_2c.npz`.

Outputs: `results/task2/{centre,swing,height,stereo_height,simple_height}/`. Look at the saved overlay / `*_check_f*.png` / `*_debug.png`
images before trusting numbers: segmentation and vertical-line detection can lock onto the wrong thing.
`--seed X Y` (click one pixel on the AO) switches to a colour-seeded tracker that is usually more robust than fusion
for a partly visible AO and a static camera. `--pitch-far/--pitch-near` replace the vanishing-point step with
inclinometer readings.
