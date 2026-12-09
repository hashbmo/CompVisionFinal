"""Fusion of Method A (colour region) and Method B2 (edges + shape) for Task 1b / 1d.

Why: A knows roughly *where* the AO is but its boundary is ragged, it cannot recover occluders
that cut the outline, and it may merge the AO with a similar-coloured region (e.g. a skylight).
B2 gives a precise, occlusion-completing outline that may leave the frame, but on its own it
often picks the wrong circle because background edges are strong and the AO outline is weak.
So B2 proposes, A decides:

1. Run A -> colour region M_A (threshold `a_threshold`).
2. Candidate circles: the Hough candidates of B2, plus one colour-guided candidate obtained by
   a least-squares circle fit to the boundary of M_A (excluding the frame and black regions).
   The extra candidate matters: the true centre is often missing from the Hough peaks.
3. Refine every candidate with B2 (circle, then ellipse when supported) and score both the plain
   and the refined outline C by   colour agreement x edge coverage^2 x visible fraction:
   - colour agreement = F1 of precision sum(S_A in C) / |C| and recall sum(S_A in C) / sum(S_A),
     with S_A = A's soft AO-probability map (more forgiving than A's hard mask);
   - edge coverage = share of C's visible outline backed by normal-aligned edges;
   - visible fraction = share of C's outline inside the usable image area.
   Each term blocks a failure seen in the data: colour alone prefers a circle around
   "AO + skylight" or small circles inside M_A; edges alone prefer background arcs and lamps;
   without the visibility term, large circles mostly outside the frame win because a short
   visible arc is easily "covered" by straight background edges.
4. Keep the best-scoring outline. Fall back to M_A if its precision or edge coverage is too low.
   (Rule chosen by analysing all candidates on the 355 test images: refining all candidates and
   adding visibility raised mean IoU from 0.672 to 0.731; thresholds between 0.3 and 0.5 change
   it by under 0.01.)
5. Mask = refined outline scaled by `b_scale` about its centre, clipped to the valid region.

Code structure: `fusion_candidates` does steps 1-3 (everything that does not depend on the score
weights), `decide` does steps 4-5, `fusion` = both + rendering. The Task 1d search reuses the two
parts: grid (a) `a_threshold` x `b_scale` (the parameters varied in 1c), grid (b) `cov_power` x
`vis_power` (the weights of edge and visibility evidence relative to colour evidence).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..morph import inner_boundary
from .b_hough import (EdgeContext, _circle_as_ellipse, _fit_circle, circle_candidates, edge_coverage,
                      ellipse_info, prepare, refine, render, to_full_res)
from .base import SegResult
from .a_kmeans import a_kmeans


def _f_beta(region: np.ndarray, colour: np.ndarray, beta: float) -> tuple[float, float, float]:
    """F_beta agreement between a candidate region and the colour evidence.
    `colour` may be a bool mask or a soft AO-probability map in [0, 1]."""
    colour = colour.astype(np.float32)
    inter = float(colour[region].sum())
    p = inter / max(np.count_nonzero(region), 1)
    r = inter / max(float(colour.sum()), 1e-6)
    if p + r == 0:
        return 0.0, p, r
    b2_ = beta * beta
    return (1 + b2_) * p * r / (b2_ * p + r), p, r


def _ellipse_region(shape, ellipse, valid):
    m = np.zeros(shape, np.uint8)
    (cx, cy), (w, h), ang = ellipse
    if not (np.isfinite([cx, cy, w, h]).all() and w > 0 and h > 0):
        return m.astype(bool)
    # cv2.ellipse needs integer geometry; use a 4x sub-pixel shift for accuracy.
    cv2.ellipse(m, (int(round(cx * 4)), int(round(cy * 4))), (int(round(w * 2)), int(round(h * 2))),
                ang, 0, 360, 1, thickness=-1, shift=2)
    return m.astype(bool) & valid


@dataclass
class Outline:
    """One candidate outline and the evidence for it (all independent of the score weights)."""
    ellipse: tuple   # working-resolution ellipse ((cx, cy), (w, h), angle)
    kind: str        # "circle", "ellipse" (from refine) or "circle (unrefined)"
    f: float         # colour agreement (F_beta against A's evidence)
    prec: float      # colour precision
    cov: float       # edge coverage of the visible outline
    vis: float       # visible fraction of the outline


@dataclass
class Candidate:
    source: str      # "hough" or "colour"
    plain: Outline   # the proposed circle
    refined: Outline # after B's refinement (least-squares circle, RANSAC ellipse)


@dataclass
class FusionEvidence:
    res_a: SegResult
    ctx: EdgeContext
    candidates: list   # list[Candidate], in proposal order (Hough by Hough score, colour last)
    colour_found: bool # A produced a non-empty colour region


def fusion_candidates(
    image_rgb: np.ndarray,
    *,
    a_threshold: float = 0.5,
    ao_colour: str | tuple[float, float] | None = None,
    n_candidates: int = 15,
    beta: float = 1.0,
    agreement: str = "soft",
    model: str = "auto",
    ellipse_method: str = "ransac",
) -> FusionEvidence:
    """Steps 1-3: run A, propose candidates, refine every one, and measure F, precision, coverage
    and visibility for the plain and the refined outline. Nothing here depends on the score weights
    (cov_power, vis_power), so a weight search can reuse one call per image (Task 1d)."""
    res_a = a_kmeans(image_rgb, threshold=a_threshold, ao_colour=ao_colour)
    ctx = prepare(image_rgb)
    h, w = ctx.usable.shape
    valid_w = cv2.resize(ctx.valid_full.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    colour_w = cv2.resize(res_a.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    evidence = colour_w if agreement == "hard" else cv2.resize(res_a.score, (w, h), interpolation=cv2.INTER_AREA)

    proposals = [(c, r, "hough") for c, r, _, _ in circle_candidates(ctx, n_candidates=n_candidates)]
    frame = np.zeros((h, w), bool)
    frame[2:-2, 2:-2] = True
    bnd = inner_boundary(colour_w, 1) & ctx.usable & frame
    ys, xs = np.nonzero(bnd)
    if len(xs) >= 20:
        c, r = _fit_circle(np.c_[xs, ys].astype(np.float64))
        if np.isfinite(r) and r > 3:
            proposals.append((c, r, "colour"))

    def measure(e, kind):
        f, prec, _ = _f_beta(_ellipse_region((h, w), e, valid_w), evidence, beta)
        cov, vis = edge_coverage(ctx, e)
        return Outline(e, kind, f, prec, cov, vis)

    candidates = []
    if colour_w.any():
        for c, r, src in proposals:
            e, kind, _, _ = refine(ctx, c, r, model=model, ellipse_method=ellipse_method)
            candidates.append(Candidate(src, measure(_circle_as_ellipse(c, r), "circle (unrefined)"),
                                        measure(e, kind)))
    return FusionEvidence(res_a, ctx, candidates, bool(colour_w.any()))


def outline_score(o: Outline, cov_power: float = 2.0, vis_power: float = 1.0) -> float:
    return o.f * o.cov**cov_power * o.vis**vis_power


def decide(candidates, colour_found: bool, *, cov_power: float = 2.0, vis_power: float = 1.0,
           n_refine: int | None = None, min_precision: float = 0.3, min_coverage: float = 0.2):
    """Steps 4-5: pick the best outline, or fall back to A.
    Returns (decision, candidate index, chosen Outline or None, score)."""
    if not candidates or not colour_found:
        return "colour_only (no candidates)", None, None, 0.0
    j0 = [outline_score(cd.plain, cov_power, vis_power) for cd in candidates]
    order = sorted(range(len(candidates)), key=lambda i: -j0[i])
    best = None
    for i in order[:n_refine]:  # n_refine=None -> all candidates
        j = outline_score(candidates[i].refined, cov_power, vis_power)
        o, sc = (candidates[i].plain, j0[i]) if j < j0[i] else (candidates[i].refined, j)  # keep the
        if best is None or sc > best[2]:                       # plain circle if refining made it worse
            best = (i, o, sc)
    i, o, sc = best
    # Fallback uses precision, not F: when A over-segments (AO + skylight) the right circle has low
    # recall against M_A, but its inside is still mostly colour-AO.
    if o.prec < min_precision or o.cov < min_coverage:
        return "colour_only (low agreement)", i, o, sc
    return "shape", i, o, sc


def fusion(
    image_rgb: np.ndarray,
    *,
    a_threshold: float = 0.5,
    b_scale: float = 1.0,
    ao_colour: str | tuple[float, float] | None = None,
    n_candidates: int = 15,
    n_refine: int | None = None,
    beta: float = 1.0,
    agreement: str = "soft",
    cov_power: float = 2.0,
    vis_power: float = 1.0,
    min_precision: float = 0.3,
    min_coverage: float = 0.2,
    model: str = "auto",
    ellipse_method: str = "ransac",
) -> SegResult:
    ev = fusion_candidates(image_rgb, a_threshold=a_threshold, ao_colour=ao_colour, n_candidates=n_candidates,
                           beta=beta, agreement=agreement, model=model, ellipse_method=ellipse_method)
    decision, i, o, sc = decide(ev.candidates, ev.colour_found, cov_power=cov_power, vis_power=vis_power,
                                n_refine=n_refine, min_precision=min_precision, min_coverage=min_coverage)
    info = {"score_threshold": 1.0 - b_scale, "a_threshold": a_threshold, "b_scale": b_scale,
            "n_candidates": len(ev.candidates), "decision": decision}
    if o is not None:
        info.update({"score": round(sc, 3), "agreement_f": round(o.f, 3), "precision": round(o.prec, 3),
                     "edge_coverage": round(o.cov, 3), "candidate_source": ev.candidates[i].source,
                     "model": o.kind})
    if decision != "shape":
        return SegResult(ev.res_a.mask, ev.res_a.score, {**info, "score_threshold": a_threshold})
    full = to_full_res(ev.ctx, o.ellipse)
    mask, score = render(ev.ctx.full_shape, full, ev.ctx.valid_full, b_scale)
    info["ellipse_full_res"] = ellipse_info(full)
    return SegResult(mask=mask, score=score, info=info)
