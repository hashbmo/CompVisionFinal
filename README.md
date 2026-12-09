# ComputerVisionSensing-Globe-Detection-Project
Group project: sphere segmentation, measurement and rotation estimation.

## Repository contents

| Path | What it is |
|---|---|
| [`task1_segmentation/`](task1_segmentation/task1.md) | **Task 1 pipeline**: colour (K-means) + edges/shape (Hough, RANSAC ellipse) and their fusion, with evaluation tools. Current best mean IoU 0.791 on the 355 test images. |
| `task1_segmentation/first_mask.py` | First baseline: edge-based circle fit (described below). |
| [`task1_segmentation/colour_grabcut.py`](task1_segmentation/COLOUR_GRABCUT.md) | Alternative: blue colour threshold + GrabCut. |

Paste this into your repository’s **README.md**:

# Sphere Segmentation — First Baseline

`first_mask.py` detects a sphere in a photograph by finding a circular boundary supported by image edges. It creates a binary mask and, when a reference mask is available, evaluates the result.

This is an **edge-based circle-fitting baseline**. It does not use a trained model or require the sphere to be a particular colour.

## Setup

Requires Python 3. Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

The dataset is **not included in this repository**. Download and extract it locally, then arrange the files as follows:

```text
Project folder/
├── task1_segmentation/
│   └── first_mask.py
├── requirements.txt
└── Dataset_25/
    ├── Easy/
    │   ├── images/
    │   └── masks/
    ├── Medium/
    │   ├── images/
    │   └── masks/
    └── Hard/
        ├── images/
        └── masks/
```

The script finds the dataset relative to its own location (in the project folder or one level above it), so it does not depend on anyone’s personal computer path. It can also read `Dataset_25.zip` if the extracted folder is absent.

## Running the script

From the project folder:

```bash
python3 task1_segmentation/first_mask.py --number 16 --difficulty Easy
```

Change the number and difficulty to select another image:

```bash
python3 task1_segmentation/first_mask.py --number 20 --difficulty Hard
```

Running without options defaults to **Easy, image 16**.

If your dataset is stored elsewhere:

```bash
python3 task1_segmentation/first_mask.py --number 16 --difficulty Easy \
  --dataset "/path/to/Dataset_25"
```

For your own photograph:

```bash
python3 task1_segmentation/first_mask.py "/path/to/photo.png"
```

An optional reference mask enables evaluation:

```bash
python3 task1_segmentation/first_mask.py "/path/to/photo.png" \
  --ground-truth "/path/to/reference_mask.png"
```

## What the script does

1. **Finds the selected image and reference mask.**  
   For Easy image 16, these are `Dataset_25/Easy/images/000016.png` and `Dataset_25/Easy/masks/000016.png`. It checks that the required files exist.

2. **Chooses an output folder.**  
   Dataset results are saved beside the script under `results/<difficulty>_<number>/`, such as `results/Easy_000016/`. Use `--output-dir` to choose another destination. Repeating a selection replaces its previous results.

3. **Reduces the image size for processing.**  
   Images wider than 640 pixels are resized to 640 pixels wide while preserving their proportions. Smaller images are not enlarged.

4. **Converts the image to grayscale and smooths it.**  
   A Gaussian blur with a standard deviation of 1.5 pixels reduces noise and fine detail before edge measurement.

5. **Measures brightness changes.**  
   Horizontal and vertical Sobel filters identify brightness changes that may indicate boundaries. These also respond to background structures and surface texture.

6. **Defines candidate circles.**  
   The search varies each circle’s centre and radius within these limits:
   - Horizontal centre: 20–80% of image width.
   - Vertical centre: 20–80% of image height.
   - Radius: 18–49% of image height.

   Circles extending outside the image are penalised. These manually chosen limits assume a large, fully visible sphere near the middle of the image.

7. **Scores the circular boundaries.**  
   For each candidate, the script samples 720 evenly spaced boundary points. It measures brightness changes across the boundary in the radial direction, counting both dark-to-light and light-to-dark transitions.

   Individual strengths are capped at 0.06 on the script’s normalised scale, limiting the influence of isolated strong edges. The average strength determines the circle’s score.

8. **Selects a circle using optimisation.**  
   Differential evolution searches for a high-scoring centre and radius, followed by the optimiser’s default polishing step. Settings include a population multiplier of 25, a maximum of 180 iterations, a convergence tolerance of `1e-7`, and random seed 7.

   This searches for a good candidate; it does not guarantee the correct circle.

9. **Creates the mask at the original image resolution.**  
   The detected centre and radius are scaled back to the original image size. Pixels inside the circle become white (`255`); pixels outside become black (`0`).

10. **Loads the reference mask for evaluation.**  
    The reference is converted to grayscale, with values greater than 127 treated as object pixels. Its dimensions must match the predicted mask.

    **The reference mask is not used to select or fit the circle.**

11. **Calculates overlap scores.**
    - **IoU:** intersection area divided by union area.
    - **Dice:** twice the intersection area divided by the sum of both mask areas.

    Both scores range from 0 to 1, where 1 means a perfect match. They measure agreement with the reference, not detection confidence.

12. **Generates a comparison figure.**  
    The figure shows the original photograph, predicted mask, and a boundary overlay:
    - **Red:** predicted boundary.
    - **Green:** supplied reference boundary.

    The IoU score appears above the overlay. All outlines and scores are generated automatically.

13. **Saves the results and prints measurements.**  
    The output includes:

    | File | Contents |
    |---|---|
    | `input.png` | Copy of the input photograph |
    | `predicted_mask.png` | Predicted binary mask |
    | `comparison.png` | Three-panel visual comparison |
    | `metrics.json` | Method, assumptions, centre, radius, and available overlap scores |

Without a reference mask, the script still produces a prediction and comparison figure, but omits the green outline and overlap scores.

## Initial result

On `Easy/images/000016.png`, the script achieved:

| Metric | Result |
|---|---:|
| IoU | 0.9563 |
| Dice | 0.9776 |

This is a **single development example**, not a dataset-wide performance result. The example image was inspected before implementation.

## Limitations

- The predicted mask is always a perfect circle, so it cannot precisely follow elliptical or irregular outlines.
- The search assumes a large, fully visible sphere near the image centre.
- Background edges and surface texture can distract the detector.
- The script always returns its best circle; it does not currently reject unreliable detections.
- Grayscale processing avoids a fixed colour requirement, but appearance changes can still alter the edges.
- High mask overlap does not guarantee an accurate centre or lowest point for later measurements.
- Dataset-wide robustness and real-time performance have not been established.

The next evaluation step is to run unchanged settings across varied Easy, Medium, and Hard images and record both successes and failures.
