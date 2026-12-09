"""Dataset_25 discovery and loading.

Conventions used throughout task1_segmentation:
- Images are RGB uint8 arrays of shape (H, W, 3). OpenCV loads BGR, so we convert once here.
- Masks are bool arrays of shape (H, W); True means "AO pixel".
- Pixel coordinates are (u, v) = (column, row) with the origin at the top-left corner.
"""
from __future__ import annotations

import hashlib
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DIFFICULTIES = ("Easy", "Medium", "Hard")
_PKG_DIR = Path(__file__).resolve().parent


def find_dataset(explicit: str | os.PathLike | None = None) -> Path:
    """Locate the extracted Dataset_25 folder.

    Search order: the explicit path, the DATASET_25 environment variable, then a
    Dataset_25 folder next to this package or in one of its parent folders.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if os.environ.get("DATASET_25"):
        candidates.append(Path(os.environ["DATASET_25"]).expanduser())
    for folder in [_PKG_DIR, *_PKG_DIR.parents][:4]:
        candidates.append(folder / "Dataset_25")
    for c in candidates:
        if (c / "Easy" / "images").is_dir():
            return c
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Dataset_25 not found. Tried:\n  {tried}\nPass --dataset or set DATASET_25.")


@dataclass(frozen=True)
class Sample:
    difficulty: str
    stem: str  # e.g. "000016"; numbering restarts in each difficulty folder
    image_path: Path
    mask_path: Path

    @property
    def key(self) -> str:
        return f"{self.difficulty}/{self.stem}"


def list_samples(root: Path, difficulties=DIFFICULTIES) -> list[Sample]:
    samples = []
    for d in difficulties:
        for img in sorted((root / d / "images").glob("*.png")):
            mask = root / d / "masks" / img.name
            if not mask.is_file():
                raise FileNotFoundError(f"Missing ground-truth mask for {img}")
            samples.append(Sample(d, img.stem, img, mask))
    return samples


def load_image(path: str | os.PathLike) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path: str | os.PathLike) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(f"Cannot read mask {path}")
    return gray > 127


def image_hash(sample: Sample) -> str:
    return hashlib.md5(sample.image_path.read_bytes()).hexdigest()


def split_tune_holdout(samples: list[Sample], holdout_frac: float = 0.25, seed: int = 0):
    """Stratified (per difficulty) split that keeps byte-identical images in the same part.

    Easy contains identical images (e.g. 000015/000017/000019), which would leak
    between tuning and hold-out sets if split independently.
    """
    rng = random.Random(seed)
    tune, holdout = [], []
    for d in sorted({s.difficulty for s in samples}):
        groups: dict[str, list[Sample]] = defaultdict(list)
        for s in samples:
            if s.difficulty == d:
                groups[image_hash(s)].append(s)
        keys = sorted(groups)
        rng.shuffle(keys)
        target = round(holdout_frac * sum(len(g) for g in groups.values()))
        taken = 0
        for k in keys:
            (holdout if taken < target else tune).extend(groups[k])
            if taken < target:
                taken += len(groups[k])
    key = lambda s: (DIFFICULTIES.index(s.difficulty), s.stem)
    return sorted(tune, key=key), sorted(holdout, key=key)
