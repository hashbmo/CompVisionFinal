"""Registry of Task 1 methods, looked up by name from the command line (evaluate / segment / sweep).

Main methods:
  a_kmeans  - colour / region: Lab K-means + boundary connectivity, no colour preset.
  b_hough   - edges + shape: Canny, circle Hough voting, least-squares circle, RANSAC ellipse.
  fusion    - B2 proposes candidate outlines, A's colour evidence judges them (Task 1b / 1d).

The other entries are variants kept for comparisons in the report (optional colour presets,
circle-only / ellipse-only shape models, the older local ellipse growth) and a trivial baseline.
"""
from __future__ import annotations

from functools import partial

from .base import SegResult
from .baselines import all_valid
from .fusion import fusion
from .a_kmeans import a_kmeans
from .b_hough import b_hough

METHODS = {
    # Trivial baseline: every non-padding pixel is AO (IoU floor, TPR = 1).
    "all_valid": all_valid,
    # Method A
    "a_kmeans": a_kmeans,                                          # default: no colour preset
    "a_kmeans_globe": partial(a_kmeans, ao_colour="globe"),        # x known globe colour
    "a_kmeans_globe_colouronly": partial(a_kmeans, ao_colour="globe", colour_mode="colour_only"),
    "a_kmeans_sun": partial(a_kmeans, ao_colour="sun"),            # x known sun colour
    # Method B2
    "b_hough": b_hough,                                            # default: circle -> RANSAC ellipse
    "b_hough_circle": partial(b_hough, model="circle"),
    "b_hough_ellipse": partial(b_hough, model="ellipse"),
    # Fusion
    "fusion": fusion,                                              # default, no colour preset
    "fusion_sun": partial(fusion, ao_colour="sun"),
    "fusion_grow": partial(fusion, ellipse_method="grow"),         # older local ellipse growth
}


def get_method(name: str):
    try:
        return METHODS[name]
    except KeyError:
        raise SystemExit(f"Unknown method '{name}'. Available: {', '.join(sorted(METHODS))}") from None


__all__ = ["METHODS", "SegResult", "get_method"]
