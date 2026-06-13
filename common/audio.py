"""Audio utility functions (shared across modules).

Single canonical implementation; legacy imports from `utils.audio` should be
updated to `common.audio`. The old `utils.audio` will be removed after the
refactor grace period.
"""
from __future__ import annotations
from pathlib import Path
from typing import Union, Tuple
import torch
import torchaudio

__all__ = ["load_audio"]


def load_audio(
    path: Union[str, Path],
    target_sr: int,
    mono: bool = True,
    dtype: torch.dtype = torch.float32,
    normalize: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Load an audio file with optional resample, channel mix and normalization.

    Args:
        path: Audio file path.
        target_sr: Desired sample rate.
        mono: If True convert multi-channel to mono by averaging.
        dtype: Output tensor dtype.
        normalize: If True, peak normalize to [-1, 1]; if max > 1 scale down.

    Returns:
        (waveform, sample_rate) where waveform shape is (channels, samples) or (1, samples) if mono.
    """
    path = Path(path)
    wav, sr = torchaudio.load(path)

    if mono and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    wav = wav.to(dtype)

    if normalize:
        peak = wav.abs().max().clamp(min=1e-9)
        if peak > 1:
            wav = wav / peak

    return wav, sr
