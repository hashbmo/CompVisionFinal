# Alternative method: colour + GrabCut

The original `first_mask.py` (also in `task1_segmentation/`) remains the edge-circle method. This independent alternative reproduces the frozen S003 blue-colour + GrabCut method. It needs only `task1_segmentation/colour_grabcut.py` and `task1_segmentation/requirements-grabcut.txt`; it does not import any project experiment modules or require experiment outputs.

## Install once

In a terminal opened in the repository folder (Python 3.10 or newer):

```bash
python3 -m venv .venv-grabcut
source .venv-grabcut/bin/activate
python -m pip install -r task1_segmentation/requirements-grabcut.txt
```

On Windows, use `py -m venv .venv-grabcut`, then `.venv-grabcut\Scripts\activate` in Command Prompt instead of `source`.

Use this separate environment to avoid changing an existing experiment environment. On subsequent sessions, activate it again before running.

## Test a dataset image

Put your extracted `Dataset_25` folder or `Dataset_25.zip` in the repository folder or one level above it. The shared layout `../Dataset/Dataset_25` (or ZIP) also works. The dataset stays on each group member's laptop.

```bash
python task1_segmentation/colour_grabcut.py
python task1_segmentation/colour_grabcut.py --difficulty Hard --number 113
```

The default is Easy image 16. For a dataset elsewhere:

```bash
python task1_segmentation/colour_grabcut.py --dataset "/path/to/Dataset_25" --difficulty Medium --number 48
```

The dataset must contain `Easy/images`, `Easy/masks`, and the equivalent Medium/Hard folders. ZIP files with or without a top-level `Dataset_25/` folder are supported without extraction.

## Test your own photo

```bash
python task1_segmentation/colour_grabcut.py "/path/to/photo.jpg"
```

Use JPG or PNG. This frozen method looks for **blue Gaia**, not orange Helios; it may fail on Helios. The earlier orange/circle GrabCut experiment is a different method. Phone EXIF orientation is applied, and images are processed at their full displayed resolution. Large phone images can take longer. Downsampling changes the experiment; it is not done silently.

Optional independently prepared reference mask:

```bash
python task1_segmentation/colour_grabcut.py "/path/to/photo.jpg" --ground-truth "/path/to/reference.png"
```

Reference and input must have identical displayed dimensions/orientation. References are used only for evaluation, never prediction. Without a reference, no IoU is claimed.

## See your results

The terminal prints a new folder under `results/colour_grabcut/` (in the repository folder) each run. Open `comparison.jpg`:

- Top left: input. Top right: colour baseline mask.
- Bottom left: final mask. Bottom right: yellow prediction outline and cyan reference, if provided.
- `predicted_mask.png`: full-resolution final binary mask.
- `colour_mask.png`: full-resolution colour baseline.
- `seed_colours.png`: navy definite background, green definite foreground, blue probable background, yellow probable foreground.
- `seed_labels.png`: raw OpenCV labels 0/1/2/3, not a binary mask.
- `metrics.json`: settings, status, versions and scores where a reference exists.

A fallback returns the colour mask if GrabCut cannot run or returns an empty cut. The terminal and metrics explicitly report this. Existing outputs are never overwritten. `--output-dir` can specify a fresh destination.

## What it does

1. Score blue colour as B - (R+G)/2, threshold at 0.03.
2. Close gaps, choose the largest connected region and fill enclosed holes.
3. Use a deep, blue-supported core as definite foreground and sufficiently distant pixels as definite background. Other pixels remain editable.
4. Run three OpenCV GrabCut iterations, seed 7. No circle or ellipse fitting.

The code is a standalone copy of the frozen S003 predictor, including its safeguards and fallback. This avoids importing unsuccessful experimental variants. Changes to this copy must be evaluated and labelled as a new method; they must not silently replace S003 results.

## Recorded development results

| Images | Colour mean IoU | Colour + GrabCut mean IoU |
|---|---:|---:|
| Easy (85) | 0.7303 | 0.7589 |
| Medium (115) | 0.7539 | 0.7730 |
| Hard (155) | 0.5950 | 0.6118 |
| All (355) | 0.6789 | 0.6993 |

81/355 final masks score below 0.5. Skylight leakage, pale/land omissions and poor initial localisation remain. These are development scores on a dataset already used during method design, not independent validation. The original circle baseline's overall mean IoU is 0.4564.

Packaging check: nine examples covering normal masks, skylight failures, occlusion and empty-cut fallback reproduced the saved S003 baseline masks, final masks and statuses exactly in the existing environment. This is a packaging check, not a new accuracy experiment. The full dataset was not rerun for packaging.

## Attribution

Thresholding and connected components build on the course's segmentation principles. The colour rule, seed construction and parameters are project choices. GrabCut is implemented by OpenCV, based on [Rother, Kolmogorov and Blake (2004)](https://www.microsoft.com/en-us/research/wp-content/uploads/2004/08/siggraph04-grabcut.pdf). Codex assisted implementation, packaging and verification; review and acknowledge that assistance in the report.

## Small GitHub addition

Files of this alternative:
- `task1_segmentation/colour_grabcut.py`
- `task1_segmentation/requirements-grabcut.txt`
- `task1_segmentation/COLOUR_GRABCUT.md`

Keep the original method. Add `.venv-grabcut/` to `.gitignore`. Keep `results/` ignored. Bulk datasets, masks and experimental evaluations are not needed to run this alternative. Historical experiment files should be preserved locally; do not delete them to tidy GitHub.
