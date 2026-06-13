"""Data utilities for KMeans training.

Handles file discovery and per-file frame iteration without loading everything into RAM.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, List
import random
import numpy as np

__all__ = [
    "list_feature_files",
    "pick_subset",
    "iter_frames",
    "normalize_frames",
]

def list_feature_files(root: Path, pattern: str) -> List[Path]:
    return sorted(root.rglob(pattern))

def pick_subset(files: List[Path], percent: float | int, seed: int) -> List[Path]:
    if percent is None or percent < 0 or percent >= 1:
        return files
    rng = random.Random(seed)
    n = max(1, int(len(files) * float(percent)))
    return sorted(rng.sample(files, n))

# New helper for centralized L2 normalization

def normalize_frames(x: np.ndarray, enable: bool) -> np.ndarray:
    """Optionally L2-normalize a 2D frame matrix row-wise.

    Args:
        x: (T, C) feature matrix.
        enable: Whether to apply normalization.
    Returns:
        Possibly normalized copy of x.
    """
    if not enable:
        return x
    n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / n

def iter_frames(files: Iterable[Path], l2_normalize: bool) -> Iterable[np.ndarray]:
    for f in files:
        x = np.load(f, mmap_mode='r')  # use memmap to avoid loading whole file into RAM
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array at {f}, got {x.shape}")
        yield normalize_frames(x, l2_normalize)
