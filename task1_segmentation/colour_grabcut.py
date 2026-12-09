"""Colour + GrabCut alternative: frozen S003 settings, no experiment-folder imports.
Original circle method remains in first_mask.py. See COLOUR_GRABCUT.md.
"""
import argparse
import io
import json
import platform
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import cv2
import numpy as np
import scipy
from scipy.ndimage import binary_fill_holes
from PIL import Image, ImageDraw, ImageOps

def appearance_score(rgb, domain='blue'):
    """Opponent colour in [-1,1]; intensity offset cancels, illumination is not invariant."""
    f=np.asarray(rgb,dtype=np.float32)/255
    r,g,b=f[...,0],f[...,1],f[...,2]
    if domain=='blue': return b-(r+g)/2
    if domain=='orange': return (r+g)/2-b
    raise ValueError(domain)


def component_mask(score, threshold=.03, gate=None):
    binary=score>=threshold
    if gate is not None: binary &= gate
    # Fixed scale-relative closing joins texture gaps; no circular outline is imposed.
    k=max(3,round(min(score.shape)*.015)//2*2+1)
    binary=cv2.morphologyEx(binary.astype('uint8'),cv2.MORPH_CLOSE,np.ones((k,k),'uint8'))
    if gate is not None: binary &= gate.astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    if n<=1: return np.zeros(score.shape,bool)
    idx=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    result=binary_fill_holes(labels==idx)
    return result if gate is None else result & gate


@dataclass(frozen=True)
class GrabCutConfig:
    foreground_margin_fraction: float
    foreground_peak_fraction: float
    background_margin_fraction: float
    blue_threshold: float
    almost_full_fraction: float
    minimum_class_pixels: int
    iterations: int
    rng_seed: int


@dataclass(frozen=True)
class Refinement:
    mask: np.ndarray
    labels: np.ndarray
    status: str
    error: str = ""


def seed_labels(rgb, a0, config):
    if rgb.shape != (*a0.shape, 3) or a0.ndim != 2 or a0.dtype != np.bool_:
        raise ValueError("Expected an RGB image and same-size binary A0 mask")
    labels = np.full(a0.shape, cv2.GC_PR_BGD, np.uint8)
    labels[a0] = cv2.GC_PR_FGD
    area = np.count_nonzero(a0)
    if area == 0:
        return labels, "empty_a0"
    if area / a0.size >= config.almost_full_fraction:
        return labels, "almost_full_a0"
    if area < config.minimum_class_pixels:
        return labels, "insufficient_foreground_samples"

    short_side = min(a0.shape)
    outside = cv2.distanceTransform((~a0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    hard_bg = outside > ceil(config.background_margin_fraction * short_side)
    labels[hard_bg] = cv2.GC_BGD
    if np.count_nonzero(hard_bg) < config.minimum_class_pixels:
        return labels, "insufficient_definite_background"

    inside = cv2.distanceTransform(a0.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    depth = max(ceil(config.foreground_margin_fraction * short_side), config.foreground_peak_fraction * float(inside.max()))
    hard_fg = a0 & (inside >= depth) & (appearance_score(rgb, "blue") >= config.blue_threshold)
    labels[hard_fg] = cv2.GC_FGD
    return labels, "eligible"


def refine(rgb, a0, config):
    labels, status = seed_labels(rgb, a0, config)
    if status != "eligible":
        return Refinement(a0, labels, status)

    result = labels.copy()
    cv2.setRNGSeed(config.rng_seed)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, result, None, None, None, config.iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error as error:
        return Refinement(a0, labels, "opencv_error", str(error))
    mask = (result == cv2.GC_FGD) | (result == cv2.GC_PR_FGD)
    if not mask.any():
        return Refinement(a0, labels, "empty_cut")
    return Refinement(mask, labels, "refined")


# Frozen S003 parameters; these are not the later seed-relaxation variants.
SETTINGS = GrabCutConfig(.03, .70, .08, .03, .99, 5, 3, 7)


def predict(rgb):
    """Receive RGB pixels only; references never enter prediction."""
    a0 = component_mask(appearance_score(rgb, "blue"), .03)
    return a0, refine(rgb, a0, SETTINGS)


def default_dataset():
    root = Path(__file__).resolve().parent.parent  # repository folder (this file is in task1_segmentation/)
    choices = [root / "Dataset_25", root / "Dataset_25.zip",
               root.parent / "Dataset_25", root.parent / "Dataset_25.zip",
               root.parent / "Dataset" / "Dataset_25",
               root.parent / "Dataset" / "Dataset_25.zip"]
    return next((p for p in choices if p.exists()), choices[0])


def load_dataset(dataset, difficulty, number):
    """Read a local folder or ZIP without extracting/changing the source."""
    filename = f"{number:06d}.png"
    if dataset.suffix.lower() == ".zip":
        with zipfile.ZipFile(dataset) as z:
            prefix = "Dataset_25/" if f"Dataset_25/{difficulty}/images/{filename}" in z.namelist() else ""
            im = Image.open(io.BytesIO(z.read(f"{prefix}{difficulty}/images/{filename}"))).convert("RGB")
            truth = Image.open(io.BytesIO(z.read(f"{prefix}{difficulty}/masks/{filename}"))).convert("L")
    else:
        im = Image.open(dataset / difficulty / "images" / filename).convert("RGB")
        truth = Image.open(dataset / difficulty / "masks" / filename).convert("L")
    return im, truth


def scores(mask, truth):
    tp = int(np.count_nonzero(mask & truth))
    union = int(np.count_nonzero(mask | truth))
    total = int(mask.sum() + truth.sum())
    return {"iou": tp / union if union else 1., "dice": 2 * tp / total if total else 1.}


def comparison(im, a0, result, truth, dest):
    """Full-resolution masks are separate; only this preview is reduced."""
    rgb = np.asarray(im).copy()
    for mask, colour in [(result.mask, (255, 190, 0)), (truth, (0, 220, 230))]:
        if mask is not None:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, contours, -1, colour, max(1, round(min(mask.shape)/400)))
    panels = [(im, "Input"), (Image.fromarray(a0.astype('uint8')*255), "Colour baseline"),
              (Image.fromarray(result.mask.astype('uint8')*255), "Colour + GrabCut"),
              (Image.fromarray(rgb), "Yellow: prediction | Cyan: reference" if truth is not None else "Yellow: prediction (no reference)")]
    canvas = Image.new("RGB", (1280, 1020), "#182431")
    draw = ImageDraw.Draw(canvas)
    for i, (panel, title) in enumerate(panels):
        x, y = (i % 2)*640, (i // 2)*510
        panel = ImageOps.contain(panel.convert('RGB'), (632, 470))
        canvas.paste(panel, (x+(640-panel.width)//2, y+30+(470-panel.height)//2))
        draw.text((x+8, y+8), title, fill="white")
    canvas.save(dest)


def main():
    parser = argparse.ArgumentParser(description="Run the frozen S003 colour + GrabCut alternative on one image.")
    parser.add_argument("image", nargs="?", type=Path, help="Own JPG/PNG photo; omitted = dataset image")
    parser.add_argument("--dataset", type=Path, default=None, help="Dataset_25 folder or ZIP")
    parser.add_argument("--difficulty", type=str.capitalize, choices=["Easy", "Medium", "Hard"], default="Easy")
    parser.add_argument("--number", type=int, default=16)
    parser.add_argument("--ground-truth", type=Path, help="Optional reference for own image, same displayed orientation/dimensions")
    parser.add_argument("--output-dir", type=Path, help="Fresh directory; existing directories are never overwritten")
    args = parser.parse_args()
    if args.number < 0:
        parser.error("--number must be nonnegative")
    if args.ground_truth and not args.image:
        parser.error("--ground-truth is only for an own image; dataset masks are loaded automatically")
    try:
        if args.image:
            source = args.image.expanduser()
            im = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
            ref = ImageOps.exif_transpose(Image.open(args.ground_truth.expanduser())).convert("L") if args.ground_truth else None
            name = source.stem
        else:
            dataset = (args.dataset or default_dataset()).expanduser()
            im, ref = load_dataset(dataset, args.difficulty, args.number)
            name = f"{args.difficulty}_{args.number:06d}"
            source = f"{dataset}/{args.difficulty}/images/{args.number:06d}.png"
        truth = np.asarray(ref) > 127 if ref is not None else None
        if truth is not None and truth.shape != (im.height, im.width):
            parser.error("Reference dimensions differ from the input. Neither is resized for scoring.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        dest = args.output_dir.expanduser() if args.output_dir else Path(__file__).resolve().parent.parent / "results" / "colour_grabcut" / f"{name}_{stamp}"
        if dest.exists():
            parser.error(f"Output already exists: {dest}. Choose a fresh directory.")
        cv2.setNumThreads(1)
        a0, result = predict(np.asarray(im))
        dest.mkdir(parents=True, exist_ok=False)
        for filename, mask in [("colour_mask.png", a0), ("predicted_mask.png", result.mask)]:
            Image.fromarray(mask.astype('uint8')*255).save(dest/filename)
        Image.fromarray(result.labels).save(dest/"seed_labels.png")
        palette = np.array([[30,45,75],[65,235,120],[70,160,245],[245,197,54]],dtype=np.uint8)
        Image.fromarray(palette[result.labels]).save(dest/"seed_colours.png")
        comparison(im, a0, result, truth, dest/"comparison.jpg")
        report = {"method": "S003 colour-initialised GrabCut", "source": str(source),
                  "dimensions": [im.width, im.height], "settings": SETTINGS.__dict__,
                  "status": result.status, "fallback_to_colour": result.status != "refined", "error": result.error,
                  "versions": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__}}
        if truth is not None:
            report.update(colour=scores(a0, truth), grabcut=scores(result.mask, truth))
        (dest/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")
        print(f"Saved: {dest.resolve()}")
        print(f"Status: {result.status}" + (" (used colour fallback)" if result.status != "refined" else ""))
        if truth is not None:
            print(f"IoU: colour {report['colour']['iou']:.6f} | GrabCut {report['grabcut']['iou']:.6f}")
        else:
            print("No reference mask supplied: no accuracy score calculated.")
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
