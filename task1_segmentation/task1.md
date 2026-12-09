# Task 1 — Extracting the AO as a binary mask

Code for Task 1 of the COMP0241 final project: two extraction methods (1a), their fusion (1b),
and tools for the ROC curves (1c) and the fusion parameter search (1d).

**Current best — `fusion`, mean IoU over all 355 test images: 0.791**
(Easy 0.934 · Medium 0.852 · Hard 0.668). No AO colour is preset, so the same code also works
on the new orange sun.

| Method (`--method`) | Idea | Easy | Medium | Hard | **All** | IoU < 0.5 |
|---|---|---:|---:|---:|---:|---:|
| `a_kmeans` | colour: Lab K-means + boundary connectivity | 0.735 | 0.638 | 0.556 | 0.625 | 118 |
| `b_hough` | edges: Canny + circle Hough + RANSAC ellipse | 0.812 | 0.646 | 0.448 | 0.599 | 136 |
| **`fusion`** | B2 proposes outlines, A's colour evidence judges | **0.934** | **0.852** | **0.668** | **0.791** | 63 |
| `all_valid` | every non-padding pixel (floor) | 0.247 | 0.246 | 0.300 | 0.270 | – |
| `colour_grabcut.py` (separate script, blue only) | blue threshold + GrabCut | 0.759 | 0.773 | 0.612 | 0.699 | 81 |
| `first_mask.py` (separate script) | first baseline: edge-based circle fit | | | | 0.456 | |

All scores are mean per-image IoU on the provided test set. **These are development scores:**
several design choices were made by looking at results on these same 355 images (see
[How the design was reached](#how-the-design-was-reached)), so they are optimistic estimates,
not independent validation.

---

## Quick start

```bash
cd ComputerVisionSensing-Globe-Detection-Project
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# check the metric code and the padding detector
python -m task1_segmentation.evaluate --selftest

# evaluate a method on the test set (all images, or chosen ones with overlays)
python -m task1_segmentation.evaluate --method fusion
python -m task1_segmentation.evaluate --method fusion --keys Easy/000016 Hard/000016 --save-overlays

# run on our own photos or video frames (no ground truth needed)
python -m task1_segmentation.segment --method fusion photo.jpg
python -m task1_segmentation.segment --method fusion --video clip.mp4 --times 60 454

# compare parameter settings in parallel
python -m task1_segmentation.sweep fusion '[{}, {"ellipse_method": "grow"}]'

# Task 1c: ROC curves of A and B on one plot
python -m task1_segmentation.roc

# Task 1d: parameter search for the fusion (two heatmaps)
python -m task1_segmentation.param_search
```

Outputs go to `results/task1/<method>/` (`per_image.csv`, `summary.json`, `overlays/`, `custom/`).
`Dataset_25/` is found automatically next to the project or one folder up; otherwise pass
`--dataset PATH` or set `DATASET_25`.

---

## Problem definition

The AO is a sphere, so its image outline is an ellipse: almost a circle in our own footage, and
stretched in the dataset by its rotation/perspective augmentation. The ground truth follows
this model:

> **ground truth = the AO's full outline, including parts hidden by occluders,
> clipped to the valid image region (the frame minus the black augmentation padding)**

Evidence, from fitting shapes to the true outline points of all 355 masks (one-off analysis, not part of this package):

- Fitting a shape to each mask's true outline gives mean IoU **0.991 for an ellipse**, but only
  0.964 / 0.929 / 0.825 (Easy / Medium / Hard) **for a circle**.
- Black occluder squares and tree branches on the AO are labelled AO (e.g. Hard/000016, Medium/000114).
- Where the AO leaves the frame or meets the padding, the mask is cut (Hard/000119, Hard/000117).

Consequence: a pure colour method can never recover occluded parts that cut the outline, so a
shape model is needed. Colour is still needed to decide which shape is the AO.

---

## Pipeline overview

```
                          Input image
                               │
                ① Valid region (remove black padding)
                  ┌────────────┴────────────┐
                  ▼                         ▼
     ② Method A: colour score map   ③ Method B2: edge pixels
     (how AO-like is each pixel)    (Canny; straight lines and edges
                  │                  near black regions removed)
                  │                         │
                  │                ④ Candidate circles
                  │                · Hough voting: 15
                  └──────────────→ · Circle fit to A's boundary: 1
                                            │
                                ⑤ Refine every candidate
                                · Least-squares circle (3 rounds, tightening tolerance)
                                · RANSAC ellipse
                                · Keep the ellipse only if it has more edge support
                                            │
                                ⑥ Score every candidate, pick the best
                                score = colour agreement × edge coverage² × visible fraction
                                            │
                                ⑦ Sanity check: is the winner trustworthy?
                          yes ┌─────────────┴─────────────┐ no
                              ▼                           ▼
                ⑧ Pixels inside the ellipse        Method A's mask
                   (clipped to the valid region)
```

The two methods fail in different ways, which is what the fusion exploits:

| | Method A (colour) | Method B2 (edges + shape) |
|---|---|---|
| Good at | rough location, without knowing the AO's colour | precise outline; completes occluded and out-of-frame parts |
| Fails when | a similar-coloured region joins the AO (bright skylight) | strong background arcs or lamps; weak AO outline |
| Example | Easy/000035: IoU 0.16 (skylight merged) | Hard/000086: picks a round lamp |
| Fusion | Easy/000035: **0.99** | |

---

## ① Valid region — `valid_region.py`

1. **Raw padding** (`raw_padding_mask`): pure-black (0,0,0) pixels 8-connected to the image
   border (connected components, Lecture 3A).
2. **Valid region** (`padding_mask`, `valid_mask`): convex hull of the non-padding pixels.
   Rotation/perspective warps keep real content convex, so the hull restores black occluder
   squares that touch the border (e.g. Hard/000094).

Checked on all 355 images: no ground-truth AO pixel falls in the padding. Masks are clipped to
the valid region; edges near raw padding or black occluders are ignored (their outlines are not
the AO's).

## ② Method A — colour / region — `methods/a_kmeans.py`

1. Downscale to 320 px wide (speed only), 5×5 Gaussian blur, convert to **CIE Lab** (lightness
   weighted 0.5 so shading on the sphere matters less than chromaticity).
2. **K-means** (K = 6, k-means++, fixed seed; Lecture 3A) on valid, non-black pixels.
3. **Which cluster is the AO?** Not by colour, but by **boundary connectivity**
   (Zhu et al., CVPR 2014): background runs off the image edge, the AO mostly does not.
   `BndCon(c) = (pixels of cluster c on the valid-region edge) / sqrt(area of c)`, turned into
   an AO probability `p(c) = exp(-BndCon² / 2σ²)` with σ relative to the smallest BndCon (so a
   large AO that touches the edge can still win).
4. Optional known colour (`ao_colour="globe"|"sun"`, off by default): multiplies `p(c)` by the
   similarity of the cluster centre to a measured Lab reference.
5. **Soft score map**: each pixel's softmax-weighted cluster membership × `p(c)`, giving a
   0–1 AO probability. This map is what 1c thresholds.
6. Mask = score ≥ 0.5 → opening → largest component → **fill holes** (restores occluders
   enclosed by the AO) → clip to valid region (Lecture 2B thresholding, 3A components).

## ③–⑤ Method B2 — edges + shape — `methods/b_hough.py`

1. **Edges** (`prepare`, `_edges`): 640 px wide, Gaussian σ = 2, **Canny** (Lecture 4A) with
   thresholds from this image's gradient distribution (90th percentile; low = 0.5 × high).
   Edges near black regions and on **long straight lines** (probabilistic Hough lines,
   ≥ 15% of the width) are removed: architecture is straight, the AO outline is curved.
2. **Circle Hough voting** (`_hough_centres`, our own implementation; Lecture 4A "the gradient
   at an edge pixel points to the centre"): every edge pixel votes along ± its gradient for all
   radii. The accumulator extends beyond the image, so **centres outside the frame** are found
   (OpenCV's `HoughCircles` cannot do this).
3. **Radius per centre** (`_best_radius`): count edge pixels on the circle whose gradient is
   radial (|cos| > 0.9); score = support × coverage (support / visible circumference). Circles
   less than 30% visible are ignored.
4. **Refinement** (`refine`):
   - **Least-squares circle** on the aligned inliers (`_fit_circle`, Kåsa's linear fit
     `x² + y² = 2ax + 2by + c`), 3 rounds with a tolerance shrinking from 4% to 1.5% of r.
   - **RANSAC ellipse** (`_ransac_ellipse`; Fischler & Bolles 1981): from edge pixels within
     ±25% of r whose gradient roughly points to the centre, repeatedly fit an ellipse to
     **5 points from 5 different angular sectors** (`cv2.fitEllipseDirect`, Fitzgibbon et al. 1999),
     reject implausible ones (axis ratio < 0.45, size outside 0.6–1.6 r, centre moved > 0.5 r),
     count normal-aligned inliers; after 300 tries keep the best and polish it by least squares
     on all its inliers. 300 tries gives about 95% chance of one all-good sample when 40% of the
     pool is true outline: `1 − (1 − 0.4⁵)³⁰⁰ ≈ 0.95`.
   - Keep the ellipse only if it has ≥ 5% more edge support than the circle; otherwise keep the circle.
5. **Output** (`render`): score = 1 − ρ, where ρ is the normalised elliptical radius (0 at the
   centre, 1 on the outline); mask = inside the outline scaled by `scale` (default 1), i.e.
   ρ ≤ scale, clipped to the valid region. The outline may leave the frame.

## ⑥–⑧ Fusion — `methods/fusion.py`

1. Run A (soft score map and mask) and B2's edge preparation.
2. **Candidates**: B2's 15 Hough candidates + one circle fitted to the boundary of A's mask
   (helps when Hough misses the AO).
3. **Refine every candidate** with B2 (circle → RANSAC ellipse).
4. **Score** each outline C (plain and refined; keep the better):

   `score = F1(C, A's soft map) × edge_coverage(C)² × visible_fraction(C)`

   - *Colour agreement F1*: precision = mean A-score inside C; recall = share of A's total score inside C.
   - *Edge coverage*: share of C's visible outline backed by normal-aligned edge pixels.
   - *Visible fraction*: share of C's outline inside the usable image.

   Each term blocks a failure we observed. Colour alone prefers a circle around "AO + skylight",
   or small circles inside A's region. Edges alone prefer background arcs and lamps. Without the
   visibility term, large circles mostly outside the frame win, because their short visible arc
   is easily "covered" by straight background edges.
5. **Fallback**: if the winner's precision < 0.3 or edge coverage < 0.2, output A's mask instead.
6. Render the winner (scaled by `b_scale`, default 1) and clip to the valid region.

Fusion parameters intended for 1d (the two parameters varied in 1c): `a_threshold` (A's score
threshold) and `b_scale` (outline scale). `a_threshold` may have little effect because the
scoring uses A's soft map; to be measured in 1d.

---

## Results and observations

- **Fusion beats both single methods** on every difficulty; failures (IoU < 0.5) drop from
  118 (A) and 136 (B2) to 63.
- **Colour presets** (`a_kmeans_globe`, `a_kmeans_sun`): telling A the globe is blue does *not*
  help on the dataset (0.585–0.623 vs 0.625), because blue excludes the white clouds. Giving the
  wrong colour (sun on the globe images) drops IoU to 0.287. The default therefore uses no colour.
- **Own footage** (`results/task1/teammate_vs_ours_sun.jpg`): on G12 (side) and G8 (bottom) frames
  of the orange sun, fusion works without any colour setting. Method A alone grabs the bright
  skylight in G8; the shape evidence corrects it. The blue-only GrabCut method fails on both
  until its colour is switched to orange.
- **Distance photos (30 Nov)** fail: the sun is only a thin sliver at the image edge, too short
  an arc to fit any shape. They need retaking with the whole AO in view.

## Task 1c: ROC curves — `roc.py`

```bash
python -m task1_segmentation.roc              # all 355 images, ~2 min on 8 cores
python -m task1_segmentation.roc --plot-only  # re-plot from the saved counts
```

### What we vary

One key parameter per method; every other parameter stays at its default.

| Method | Parameter varied | Range | Default |
|---|---|---|---|
| A `a_kmeans` | **colour-score threshold t** | 0 → 1.01 (42 values) | 0.5 |
| B `b_hough` | **outline scale s** (fitted ellipse scaled about its centre) | 0 → ∞ (33 values) | 1.0 |

### Why these two

- **They control false positives vs false negatives directly.** A lower t accepts less AO-like
  pixels (fewer misses, more false alarms); a larger s grows the outline (same trade-off).
- **They give a real curve.** Both move the mask in one direction only, from "nothing is AO"
  (0,0) to "everything is AO" (1,1).
- **They are the methods' final decision**, not an internal step: t decides how AO-like a pixel
  must be; s decides where exactly the boundary is drawn.
- **s is relative, not in pixels**: AO radii in the test set range from about 50 to 400 px, so a
  fixed pixel offset would mean very different things for a small and a large AO.

Not chosen: the number of clusters k (A) and the Canny thresholds (B). They change *which*
region or circle is found, not how much is accepted, so TPR and FPR jump around and give
scattered points, not a curve. Limitation of s: it never changes which ellipse B picked, so
images where B picked the wrong circle pull B's whole curve down.

### How it is computed

1. Run each method **once** per image with default parameters.
2. A: for every t, rebuild the mask exactly as A does (`score >= t`, then opening, largest
   component, hole filling), so every point is a mask A can really output.
   B: the fitted ellipse does not depend on s, so all masks come from one score map
   (score = 1 − ρ, ρ = normalised elliptical radius; mask = ρ ≤ s).
3. Count TP / FP **inside the valid region only** (the black padding is never AO; counting it
   would only add true negatives and make every FPR look smaller).
4. **Pool** the counts of all 355 images (micro-average), then TPR = TP / AO pixels and
   FPR = FP / background pixels. AUC by the trapezoid rule.
5. Check: at the defaults (t = 0.5, s = 1) the counts equal those of the methods' own masks,
   for every image.

### Result

| Subset | AUC A | AUC B | A at t = 0.5 (TPR / FPR) | B at s = 1 (TPR / FPR) | Fusion (TPR / FPR) |
|---|---:|---:|---|---|---|
| Easy | 0.957 | 0.955 | 0.895 / 0.060 | 0.899 / 0.047 | 0.961 / 0.005 |
| Medium | 0.929 | 0.894 | 0.768 / 0.056 | 0.814 / 0.092 | 0.904 / 0.019 |
| Hard | 0.885 | 0.749 | 0.674 / 0.084 | 0.629 / 0.160 | 0.800 / 0.087 |
| All | **0.920** | **0.841** | 0.754 / 0.068 | 0.747 / 0.107 | **0.868 / 0.043** |

- A separates AO from background better than B (higher AUC), mainly on Hard images; on Easy
  they are equal.
- B's pooled IoU is highest exactly at s = 1: the fitted outline is neither too big nor too small.
- A's best Youden's J is at t ≈ 0.18 (lower than the default 0.5), so A's default is on the
  cautious side. We report this but do not change the default, since it was found on the test set.
- The fusion point (Task 1b) lies above and to the left of both curves: no threshold of A or B
  alone reaches it.

Plots: `results/task1/roc/roc.png` (with a low-FPR zoom), `roc_by_difficulty.png`.
Numbers: `summary.json`, `curves.csv`.

## Task 1d: parameter search for the fusion — `param_search.py`

```bash
python -m task1_segmentation.param_search             # both grids, ~13 min on 8 cores
python -m task1_segmentation.param_search --plot-only # re-analyse and re-plot the saved counts
```

### What we vary: two heatmaps

| Grid | x | y | Why |
|---|---|---|---|
| (a) | `b_scale` 0.80–1.20 (0.01 steps near 1) | `a_threshold` 0.20–0.80 | the brief asks for the 1c parameters |
| (b) | `cov_power` 0–4 | `vis_power` 0–3 | the fusion's own decision. It picks the candidate with the largest F × cov^α × vis^β; only the ratio of exponents matters, so with F's exponent fixed at 1, α and β are *all* the freedom in how edge and visibility evidence are weighed against colour. (0, 0) = colour only, β = 0 = no visibility term. |

### Metric and selection rule (fixed before looking at the results)

- **Metric: mean per-image IoU.** One parameter pair gives one mask per image, i.e. a single ROC
  point, so AUC is not defined per cell. Youden's J is shown as a second heatmap, but it barely
  penalises false positives (the background is much larger than the AO), so it favours larger
  masks; IoU charges false positives relative to the AO's size.
- **Rule: most stable cell of the near-best plateau.** Take every cell within 0.005 of the best
  mean IoU; pick the one whose largest drop to any of its 8 neighbours is smallest. A lucky single
  peak is not chosen.
- **Split:** heatmaps and selection on the tuning split (266 images); the choice is compared with
  the 1b default on the hold-out split (89 images), image by image, with a bootstrap 95% interval.
  4-fold cross-validation checks whether the choice is stable. The 1b defaults were set during
  development on all 355 images, so the hold-out comparison favours the defaults if anything.

### How it is computed

The fusion was split into `fusion_candidates` (everything that does not depend on the weights) and
`decide` (pick a candidate or fall back); `fusion` calls both and gives identical results.
(a): the fusion runs once per `a_threshold`; every `b_scale` comes from the same score map (as in 1c).
(b): `fusion_candidates` runs once per image; each candidate's evidence and TP/FP are recorded and
`decide` is replayed for every weight pair. Both grids reproduce the default fusion exactly
(mean IoU 0.7911, every image identical).

### Result

| | (a) `a_threshold` × `b_scale` | (b) `cov_power` × `vis_power` |
|---|---|---|
| 1b default | (0.5, 1.0) | (2.0, 1.0) |
| 1d choice | **(0.6, 1.01)** | **(1.75, 1.25)** |
| tuning split, default → choice | 0.797 → 0.800 | 0.797 → 0.802 |
| **hold-out**, default → choice | 0.773 → 0.763 | 0.773 → **0.791** |
| hold-out mean difference [95% CI] | −0.010 [−0.038, +0.015] | **+0.019 [+0.003, +0.037]** |
| hold-out images better / worse (> 0.01) | 15 / 16 | 7 / 4 |
| hold-out failures (IoU < 0.5), default → choice | 18 → 20 | 18 → 14 |
| 4-fold CV choices | t = 0.2, 0.2, 0.35, 0.75; s = 1.01 every time | (1.5, 1.25), (2.25, 1.5), (1.75, 1.25), (2.0, 1.5) |
| CV mean IoU, choice vs default | 0.788 vs 0.791 | 0.796 vs 0.791 |

Reading the two heatmaps (`results/task1/param_search/param_search.png`):

- **(a) is a ridge.** `b_scale` has a sharp peak at 1.01 in every difficulty (profiles in
  `param_search_details.png`): the fitted outline is about 1% too small on average, consistent with
  shrinking costing more than growing. The peak is the same in all four CV folds.
- **`a_threshold` looks flat on average but is not stable.** About a third of the images change
  when t changes, some by more than 0.6 IoU (Hard/000151: 0.92 at t = 0.5, 0.28 at t = 0.6),
  because t switches which candidate wins (the colour candidate is fitted to A's thresholded mask)
  or what the fallback outputs. Gains and losses cancel; the CV choice of t jumps between 0.2 and
  0.75. Conclusion: t should not be tuned; the hold-out confirms no improvement. The subsets do
  not agree either (tuning split: Hard 0.69 → 0.71 from t = 0.2 to 0.8, Medium 0.84 → 0.82), so the
  best t depends on the scene.
- **(b) has a clear structure and a broad plateau.** cov_power = 0 (colour only) gives about
  0.67; vis_power = 0 is clearly worse everywhere; the plateau spans roughly cov_power 1.25–3.5 and
  vis_power 0.75–2.5, and the 1b default lies on it. The choice gives a small but significant
  hold-out gain, coming from a few Hard images (Hard/000123: 0.43 → 0.92, Hard/000104: 0.47 → 0.91);
  78 of 89 hold-out images do not change.

Comparison images (default vs choice, red = prediction, green = ground truth):
`compare_a_Hard_000151.jpg`, `compare_b_Hard_000123.jpg` (both from the hold-out split), and our own
frames `compare_own_*.jpg` (G12 at 60 s and 454 s, G8 at 300 s).

### Discussion points

- **Why parameters matter only on some images.** On our own sun frames grid (b)'s choice changes
  0 pixels and grid (a)'s 0.2–0.6% (only the 1% scale): the orange sun is uniform and its outline
  is strong, so colour, edge and visibility evidence all agree on one candidate. The weights only
  matter when the evidence conflicts: low contrast and reflections (Hard/000151, washed-out
  globe), a large outline that follows straight image edges (Hard/000123), clutter and occluders.
  That is where lighting, texture and noise enter.
- **Hard/000123:** the default winner is a large Hough ellipse whose visible outline is fully
  "covered" (coverage 1.0) because it runs along straight frame and padding edges, although its
  colour precision is only 0.45. With cov² that perfect coverage dominates. With the 1d weights
  the colour candidate (precision 0.80, coverage 0.37) wins: 0.43 → 0.92.
- **Hard/000151:** at t = 0.5 the correct outline comes from the colour candidate (fitted to A's
  thresholded region). At t = 0.6 A's region on the washed-out globe changes, the colour candidate
  loses, and a small Hough ellipse inside the AO wins: 0.92 → 0.28 for a threshold change of 0.1.
- **Duplicates weigh more:** Easy/000056/57/58 are the same image (all in the hold-out split), so
  one change counts three times (0.82 → 0.38 under grid (a)'s choice).
- **What to use:** for the final method we would keep `a_threshold` = 0.5 (no reliable gain),
  consider `b_scale` = 1.01 (consistent but tiny), and adopt (1.75, 1.25) for the weights only with
  the caveat that the gain is small, comes from a few Hard images, and its interval is close to 0.
- **Better than tuning t:** if every image could use its best t, the mean IoU would be about 0.83
  instead of 0.79. Proposing colour candidates at several thresholds and letting the score choose
  would follow the fusion's own hypothesise-and-verify idea (future work, not tested).

## Discussion points for the report

Points that came up while building and analysing the methods, each with its evidence. Figures
are in `results/task1/` (local only; `results/` is not in git). All numbers are on the 355 test
images unless stated otherwise.

### Data and problem definition

- **Two-step padding detection is necessary.** "Pure black and connected to the border" alone
  also removes real black things that touch the border: the hanging cable (Medium/000091), tree
  branches (Medium/000111), occluder squares at the frame (Hard/000148), even in images with no
  padding at all. It would delete ground-truth AO pixels in 45 images; the convex hull of the real
  content (augmentation keeps it convex) brings this to 0. Figures `raw_vs_hull_no_padding.jpg`,
  `padding_examples.jpg`.
- **The same black pixels are used in two opposite ways**: as a region they are kept (occluders
  count as AO, so the mask is clipped with the hull), as an edge source they are discarded
  (occluder outlines are not the AO outline, so B ignores edges near any black region).
- **Small limitation of the hull**: where the content border is curved inwards (Hard/000094,
  bottom right) the hull admits a thin strip of padding. Harmless, since A ignores near-black
  pixels and B ignores edges near black regions. Figure `findcontours_demo.jpg`.
- **Duplicate images** in Easy (000015/17/19, 040/042, 056/057/058, 065/066) are counted more than
  once in the mean IoU.

### 1a, Method A (colour)

- **What the background prior assumes.** Boundary connectivity assumes the background runs off
  the frame and the AO does not. It is a *relative* test ("which cluster touches the frame
  least"), so a large AO touching the frame can still win (Hard/000116: AO outline 63% on the
  frame, IoU 0.90). Frame contact is not the main failure:

  | AO outline on the frame | images | BndCon (default) | BndCon × blue | blue only | fusion |
  |---|---:|---:|---:|---:|---:|
  | 0% | 264 | 0.618 | 0.580 | 0.600 | 0.788 |
  | 0–10% | 78 | 0.643 | 0.606 | 0.699 | 0.810 |
  | 10–25% | 9 | 0.731 | 0.706 | 0.703 | 0.676 |
  | > 25% | 4 | 0.520 | 0.252 | 0.453 | 0.909 |

  (The frame-contact grouping uses the ground truth, so it is for analysis only.)
- **The real failure: white clouds have no chroma.** In Lab the clouds have a ≈ b ≈ 0, like white
  walls, concrete and lamps. K-means splits the globe into blue / white / brown clusters and the
  white one joins the background (Hard/000118: A 0.10, fusion 0.96); a "blue" colour prior misses
  the clouds instead (Medium/000068: blue only 0.07, BndCon 0.79). The two cues fail on different
  images (blue better by > 0.1 on 58 images, BndCon on 63), have equal means (0.623 vs 0.625),
  and multiplying them is worse (0.585). This motivates using shape to arbitrate. Figure
  `bndcon_vs_colour.jpg`.
- **Why no colour preset by default**: a wrong preset (sun colour on the globe images) drops A to
  0.287, and the AO changed from the blue globe to the orange sun. The sun is uniformly orange
  (chroma about 53 against about 8 for the background), so colour should be more reliable on our
  own footage than on the dataset; the hue is close to the warm Marshgate background, so the
  separation comes from chroma.
- **Resolution: downscaling helps A, it does not just save time.** Single thread, per image:

  | work width | 160 | **320 (default)** | 640 | 1280 (full) |
  |---|---:|---:|---:|---:|
  | mean IoU | 0.662 | 0.625 | 0.608 | 0.573 |
  | seconds | 0.05 | 0.11 | 0.38 | 1.67 |

  Downscaling is a low-pass filter: it averages away cloud and window texture that would split
  the AO into several clusters, and the fixed 5×5 blur and 2-px edge band act more strongly at
  low resolution. The boundary cost is small (about ±4 px at 320), and in the fusion the final
  boundary comes from B anyway. 320 was set for speed and is kept: choosing 160 from this table
  would be tuning on the test set (it could be checked on `split_tune_holdout`).
- **Trivial baseline**: `all_valid` (every valid pixel is AO) scores 0.270; any method must be
  judged against this floor. Its TPR is 1 by construction, which also checks the metric code.

### 1a, Method B (edges + shape)

- **Own circle Hough** instead of `cv2.HoughCircles`, because the accumulator must extend beyond
  the image to find AO centres outside the frame.
- **Iterative least squares is the K-means idea applied to shape**: assign edge pixels to the
  current circle (inlier or not), refit the circle to the inliers (Kåsa's fit is linear, one
  `lstsq`), repeat with a tighter tolerance. Like K-means it needs a good start: if the first
  inlier set is wrong it stays wrong. RANSAC does not depend on the start; replacing the local
  ellipse growth by RANSAC raised the fusion from 0.729 to 0.791 (tilted ellipses far from the
  start circle). Figures `explain_refine_medium016.jpg`, `explain_ransac_medium016.jpg`.
- **Methods beyond the lectures** (least-squares circle and ellipse fitting, RANSAC) are allowed
  by the brief if cited: Kåsa 1976, Fitzgibbon et al. 1999, Fischler & Bolles 1981. The lectures
  covered Canny and the circle Hough transform (4A) and K-means (3A); 4B mentions outliers
  "later".
- **`b_hough` alone keeps only its top Hough candidate.** It is the 1a method and the 1c curve,
  and it is the control for the fusion: both use the same edge, Hough and fitting code, so the
  fusion's gain comes only from how the candidate is chosen.
- **Failure modes**: very short visible arcs (the 30 Nov distance photos, where the sun is a
  sliver at the image edge), strong round distractors (lamps), weak AO outline.

### 1b, Fusion

- **It is decision-level fusion (hypothesise and verify), not "pick A or B".** B proposes 16
  outlines (15 Hough + 1 fitted to A's boundary), every one is refined, and each is verified by
  colour (A) and edge (B) evidence together:

  | approach | mean IoU | IoU < 0.5 |
  |---|---:|---:|
  | A alone / B alone | 0.625 / 0.599 | 118 / 136 |
  | pixel-level A AND B / A OR B | 0.559 / 0.619 | 145 / 137 |
  | oracle: better of A and B per image (uses ground truth) | 0.778 | 60 |
  | **fusion** | **0.791** | 63 |

  Pixel-level fusion adds the errors of both methods. The fusion beats even the oracle that picks
  the better of A and B, so its answer is often neither method's own answer.
- **Worked example, Medium/000016**: A alone 0.44; B's top Hough candidate 0.77; the fusion picks
  B's second candidate refined to an ellipse, 0.94. The colour candidate ranked last before
  refinement and second after it. This is why every candidate is refined (0.672 → 0.731 when
  refining all and adding visibility).
- **Each score term blocks one failure**: colour agreement F rejects round background objects,
  edge coverage rejects regions with the AO's colour but no outline ("AO + skylight"), visible
  fraction rejects big circles mostly outside the frame. On Medium/000016 the best candidate by
  coverage alone (0.65, but only 41% visible) and by visibility alone (a small background circle)
  are both wrong; only the product picks the right one. Figure `cov_vs_vis.jpg`.
- **Coverage vs visibility**: visibility = how much of the outline *can* be checked (inside the
  frame, not on padding or black regions); coverage = how much of that part *is* confirmed by
  Canny edges with matching direction. Their product is the share of the whole outline that is
  confirmed. No ground truth is used: the edges are all edges of the image, computed before any
  candidate exists; a candidate is a hypothesis that is checked against them. Figure
  `edges_used_by_cov.jpg`.
- **Fallback uses precision, not F1**: when A over-segments (AO + skylight), the correct circle
  has low recall against A but its inside is still mostly AO-coloured.
- **Remaining errors**: picking the best existing candidate per image would give about 0.82–0.84,
  so the rest is candidate generation, mostly Hard images. Hard/000098 fails in every method
  (0.00): a good failure case to show.

### 1c, ROC curves

- **A's clean-up is re-run at every threshold**, because the brief asks to vary a parameter of
  the method, so every point is a mask A can really output. Opening and "largest component" are
  non-linear, so the curve could jump (at a low threshold the AO can merge with a background
  region). The pooled curve turned out monotone (0 reversals); a raw-score curve without clean-up
  could be added for comparison.
- **Honest limitation of B's parameter**: the scale s only grows or shrinks the ellipse B has
  already chosen; it never changes *which* circle is chosen. B's curve therefore measures boundary
  placement, and images where B chose the wrong circle pull the whole curve down (AUC 0.749 on
  Hard vs 0.955 on Easy). The parameter that does change the choice, the Canny threshold, does
  not move TPR and FPR monotonically, so it cannot give a ROC curve; it belongs in a sensitivity
  analysis instead.
- **Relative scale, not pixels**: AO radii range from about 50 to 400 px; 10 px is 20% of a small
  AO and 2.5% of a large one.
- **Pooled counting**: all pixels of all images are summed before computing TPR and FPR (standard
  for ROC; images with a large AO weigh more). This is why the fusion's pooled IoU (0.778)
  differs from its mean per-image IoU (0.791). Say which one each number is.
- **Only the valid region is counted**: padding (about 20% of the pixels on average) is never AO;
  counting it would add true negatives and make every FPR look smaller.
- **Findings** (see the 1c section): A ranks pixels better than B (AUC 0.920 vs 0.841), equal on
  Easy; B's pooled IoU peaks exactly at s = 1, so its fitted outline has no size bias; A's best
  Youden's J is at t ≈ 0.18 (default 0.5 is cautious) but the default is not changed because
  this was seen on the test set; the fusion point lies above and left of both curves.

### 1d

- See the Task 1d section above: the 1c grid is a ridge (scale) with an axis that is flat on
  average but unstable per image (threshold); the weight grid has a broad plateau; only the weight
  choice improves the hold-out split, slightly and significantly. Mean IoU hides large per-image
  changes, so report the per-image counts with every average.

### Self-reflection

- **Development scores**: several choices were made by looking at results on the same 355
  images (minimum visibility 0.3, the fusion score form, refine-all, the fallback thresholds;
  see the parameter table below). Others were set beforehand. A tune/hold-out split
  (`data.split_tune_holdout`) exists but has not been used yet.
- **Library vs own code**: Canny, K-means, `HoughLinesP` and `fitEllipseDirect` come from OpenCV;
  the circle Hough voting, boundary connectivity, RANSAC loop, candidate scoring and fallback are
  our own implementations.
- **AI assistance** must be acknowledged in the report, as the brief requires for LLM use.

## How the design was reached

Each change came from analysing failures, not from blind tuning, but most analyses used the same
355 test images, so the scores above are development scores.

| Step | Finding | Change | Mean IoU |
|---|---|---|---:|
| A v1 | Clusters picked by "solid region" also select walls | boundary connectivity | 0.26 → 0.625 |
| B2 v1 | Long straight architectural edges create fake arcs | remove Hough lines ≥ 15% width | 0.544 → 0.573 |
| Fusion v1 | Colour agreement alone picks "AO + skylight" circles | × edge coverage | 0.486* → 0.635 |
| Fusion v2 | Soft A map, squared coverage | soft agreement, coverage² | 0.635 → 0.671 |
| Fusion v3 | Logged every candidate's features and IoU: wrong picks were big circles mostly outside the frame; the right candidate was often not refined (top-3 only) | refine all candidates, × visible fraction, fallback precision 0.3 | 0.671 → 0.729 |
| Fusion v4 | Local ellipse growth cannot reach outline far from the start circle (tilted ellipses) | RANSAC ellipse (parameters set before testing) | 0.729 → **0.791** |

\* on 10 hand-picked hard images.

A diagnostic showed that picking the best existing candidate for every image would give about
0.82–0.84, so after v4 the remaining errors are partly selection and partly candidate generation
(mostly Hard images).

### Where each parameter came from

| Parameter | Value | Source |
|---|---|---|
| K, Lab lightness weight, A threshold | 6, 0.5, 0.5 | set a priori; sweeps show results insensitive (0.62–0.64) |
| BndCon σ multiplier | 1.5 | a priori, **not yet checked** |
| Near-black threshold | 8 | a priori |
| Canny percentile / low ratio / blur σ | 90 / 0.5 / 2 | a priori, **not yet checked** |
| Straight-line length | 15% of width | a priori reasoning, confirmed on the test set |
| Gradient alignment | \|cos\| > 0.9 (≈ 26°) | a priori, **not yet checked** |
| Minimum visible fraction (B2) | 0.3 | chosen on the test set |
| RANSAC band / sectors / tries / plausibility limits | 25%, 12, 300, see above | a priori |
| Ellipse acceptance | +5% support, axis ratio ≥ 0.45 | a priori, **not yet checked** |
| Fusion score form, refine-all, soft agreement | see above | chosen on the test set |
| Fallback thresholds | precision 0.3, coverage 0.2 | chosen on the test set (0.3–0.5 changes IoU < 0.01) |
| Reference colours (optional) | globe, sun | measured: globe from ground-truth pixels of Easy images, sun from G12 video |

## Code layout

```
task1_segmentation/
  data.py          dataset discovery and loading (RGB uint8 images, bool masks), duplicate-aware split
  valid_region.py  augmentation padding / valid region
  morph.py         mask clean-up helpers (opening, largest component, hole filling, boundary)
  metrics.py       confusion counts, IoU/Dice/TPR/FPR, pooled ROC accumulator
  viz.py           prediction / ground-truth overlays
  evaluate.py      evaluate one method on Dataset_25 (+ --selftest)
  segment.py       run a method on any image or video frame
  sweep.py         compare parameter settings in parallel
  roc.py           Task 1c ROC curves (one key parameter per method)
  param_search.py  Task 1d heatmaps, selection rule, hold-out and CV comparison
  first_mask.py    standalone first baseline (edge circle fit), run as python task1_segmentation/first_mask.py
  colour_grabcut.py standalone blue colour + GrabCut alternative, see COLOUR_GRABCUT.md
  methods/
    base.py        SegResult(mask, score, info) interface
    baselines.py   all_valid
    a_kmeans.py    Method A
    b_hough.py     Method B (also provides prepare / circle_candidates / refine / render for fusion)
    fusion.py      fusion
    __init__.py    registry of method names used on the command line
```

Every method has the signature `segment(image_rgb) -> SegResult(mask, score, info)`. Images are
RGB uint8, masks are bool, pixel coordinates are (u, v) = (column, row).

## Dataset notes

- 355 image/mask pairs, 1280×800. Our own camera frames are 1280×720.
- Black (0,0,0) augmentation padding appears in most images, including 66 of 85 Easy images.
- Byte-identical images in Easy: 000015/000017/000019, 000040/000042, 000056/000057/000058,
  000065/000066. `data.split_tune_holdout` keeps each group on the same side of a split.

## References

- Canny, *A Computational Approach to Edge Detection*, IEEE TPAMI 1986.
- Duda & Hart, *Use of the Hough Transformation to Detect Lines and Curves in Pictures*, CACM 1972.
- Fischler & Bolles, *Random Sample Consensus*, CACM 1981.
- Fitzgibbon, Pilu & Fisher, *Direct Least Square Fitting of Ellipses*, IEEE TPAMI 1999 (`cv2.fitEllipseDirect`).
- Kåsa, *A Circle Fitting Procedure and its Error Analysis*, IEEE Trans. Instrum. Meas. 1976.
- Lloyd, *Least Squares Quantization in PCM*, IEEE Trans. Inf. Theory 1982 (K-means).
- Zhu, Liang, Wei & Sun, *Saliency Optimization from Robust Background Detection*, CVPR 2014 (boundary connectivity).
