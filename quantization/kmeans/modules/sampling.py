"""Sampling & counting utilities for KMeans training."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, List, Tuple
import random
import numpy as np

from .data import normalize_frames

__all__ = [
    "scan_total_frames",
    "estimate_total_frames",
    "reservoir_sample_frames",
    "build_warmup_matrix",
    "fast_frame_sample",
]

def scan_total_frames(files: List[Path]) -> tuple[int, int]:
    total, dim = 0, None
    for f in files:
        arr = np.load(f, mmap_mode='r')  # memmap to keep it cheap
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array at {f}, got {arr.shape}")
        if dim is None:
            dim = int(arr.shape[1])
        total += int(arr.shape[0])
    if dim is None:
        raise RuntimeError("Could not infer feature dimension")
    return total, dim

def estimate_total_frames(files: List[Path], approx: bool, max_files: int, seed: int) -> tuple[int, int, bool]:
    if (not approx) or len(files) <= max_files:
        t, d = scan_total_frames(files)
        return t, d, True
    rng = random.Random(seed)
    sample = rng.sample(files, max_files)
    s_frames, dim = 0, None
    for f in sample:
        arr = np.load(f, mmap_mode='r')  # memmap
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array at {f}, got {arr.shape}")
        if dim is None:
            dim = int(arr.shape[1])
        s_frames += int(arr.shape[0])
    if dim is None:
        raise RuntimeError("Could not infer feature dimension from sample")
    est = int((s_frames / len(sample)) * len(files))
    return est, dim, False

def reservoir_sample_frames(frames_iter: Iterable[np.ndarray], max_frames: int, seed: int) -> np.ndarray:
    if max_frames is None or max_frames < 0:
        return np.concatenate(list(frames_iter), axis=0)
    rng = np.random.default_rng(seed)
    buf = None
    total = 0
    for x in frames_iter:
        for row in x:
            total += 1
            if buf is None:
                buf = np.empty((max_frames, row.shape[0]), dtype=row.dtype)
            if total <= max_frames:
                buf[total - 1] = row
            else:
                j = rng.integers(0, total)
                if j < max_frames:
                    buf[j] = row
    if buf is None:
        raise RuntimeError("No frames found")
    if total < max_frames:
        buf = buf[:total]
    return buf

def build_warmup_matrix(files: List[Path], n_clusters: int, warmup_fpc: int, l2_normalize: bool) -> np.ndarray:
    target = max(int(n_clusters) * warmup_fpc, int(n_clusters))
    segs, collected = [], 0
    for f in files:
        if collected >= target:
            break
        x = np.load(f, mmap_mode='r')  # memmap
        take = min(x.shape[0], target - collected)
        seg = np.array(x[:take], copy=True)
        seg = normalize_frames(seg, l2_normalize)
        segs.append(seg)
        collected += take
    mat = np.concatenate(segs, axis=0)
    if mat.shape[0] < n_clusters:
        raise ValueError("Insufficient warmup frames")
    return mat

def fast_frame_sample(files: List[Path], target_frames: int, l2_normalize: bool, seed: int, oversample_factor: float = 1.05) -> np.ndarray:
    if target_frames <= 0:
        raise ValueError("target_frames must be >0 for fast_frame_sample")
    rng_py = random.Random(seed)
    shuffle_files = files[:]
    rng_py.shuffle(shuffle_files)
    collected = 0
    chunks: list[np.ndarray] = []
    for f in shuffle_files:
        x = np.load(f, mmap_mode=None)  # memmap for cheap open
        x = normalize_frames(x, l2_normalize)
        chunks.append(x)
        collected += x.shape[0]
        if collected >= target_frames * oversample_factor:
            break
    if not chunks:
        raise RuntimeError("No frames collected for validation sample")
    mat = np.concatenate(chunks, axis=0)
    if mat.shape[0] <= target_frames:
        return mat
    rng_np = np.random.default_rng(seed)
    idx = rng_np.choice(mat.shape[0], size=target_frames, replace=False)
    return mat[idx]
