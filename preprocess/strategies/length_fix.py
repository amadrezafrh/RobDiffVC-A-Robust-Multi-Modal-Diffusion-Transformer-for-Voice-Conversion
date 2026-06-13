"""
Length-fixing strategies (concat, cut, ignore, custom hook).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, List, Optional, Tuple
import torch


@dataclass
class LengthConfig:
    min_sec: float
    max_sec: float
    sample_rate: int
    split_long_audio: bool = True
    drop_short_remainders: bool = True
    concat_target: str = "random"  # random | max | fixed
    fixed_target_sec: Optional[float] = None


def seconds_to_samples(sec: float, sr: int) -> int:
    return int(round(sec * sr))


def cut_strategy(waveform: torch.Tensor, cfg: LengthConfig) -> List[torch.Tensor]:
    """
    Split a single waveform into <=max_sec chunks; drop remainder < min_sec if needed.
    Returns list of chunks (may be empty if too short).
    """
    n = waveform.size(1)
    max_len = seconds_to_samples(cfg.max_sec, cfg.sample_rate)
    min_len = seconds_to_samples(cfg.min_sec, cfg.sample_rate)

    if n < min_len:
        return []
    if n <= max_len:
        return [waveform]

    chunks: List[torch.Tensor] = []
    i = 0
    while i + max_len <= n:
        chunks.append(waveform[:, i:i+max_len])
        i += max_len
    # remainder
    rem = n - i
    if rem >= min_len:
        chunks.append(waveform[:, i:])
    elif not cfg.drop_short_remainders and rem > 0:
        chunks.append(waveform[:, i:])
    return chunks


def ignore_strategy(waveform: torch.Tensor, cfg: LengthConfig) -> List[torch.Tensor]:
    n = waveform.size(1)
    min_len = seconds_to_samples(cfg.min_sec, cfg.sample_rate)
    max_len = seconds_to_samples(cfg.max_sec, cfg.sample_rate)
    if min_len <= n <= max_len:
        return [waveform]
    if n > max_len and cfg.split_long_audio:
        return cut_strategy(waveform, cfg)
    return []


def concat_finalize(buffer: List[torch.Tensor], cfg: LengthConfig) -> List[torch.Tensor]:
    if not buffer:
        return []
    cat = torch.cat(buffer, dim=1)
    max_len = seconds_to_samples(cfg.max_sec, cfg.sample_rate)
    if cat.size(1) > max_len:
        cat = cat[:, :max_len]
    min_len = seconds_to_samples(cfg.min_sec, cfg.sample_rate)
    return [cat] if cat.size(1) >= min_len else []


def concat_stream(
    waveforms: Iterable[torch.Tensor],
    cfg: LengthConfig,
    target_sec: Optional[float] = None,
) -> List[torch.Tensor]:
    """
    Accumulate waveforms until reaching target within [min, max].
    Handles very large waveforms by slicing and emitting multiple segments
    as thresholds are reached.
    """
    import random
    if cfg.concat_target == "fixed" and target_sec is None:
        target_sec = float(cfg.fixed_target_sec or cfg.max_sec)
    if cfg.concat_target == "random":
        target_sec = None
    if cfg.concat_target == "max":
        target_sec = cfg.max_sec

    min_len = seconds_to_samples(cfg.min_sec, cfg.sample_rate)
    max_len = seconds_to_samples(cfg.max_sec, cfg.sample_rate)

    out: List[torch.Tensor] = []
    buf: List[torch.Tensor] = []
    total = 0
    thr_samples: Optional[int] = None  # threshold in samples for current segment

    def new_threshold() -> int:
        if target_sec is None:
            return random.randint(min_len, max_len)
        return seconds_to_samples(target_sec, cfg.sample_rate)

    def flush(allow_short: bool = False):
        nonlocal buf, total, thr_samples
        if not buf:
            return
        cat = torch.cat(buf, dim=1)
        # enforce max_len
        if cat.size(1) > max_len:
            cat = cat[:, :max_len]
        if cat.size(1) >= min_len or allow_short:
            out.append(cat)
        buf = []
        total = 0
        thr_samples = None  # reset for next segment

    for w in waveforms:
        start = 0
        n = w.size(1)
        # Process this waveform potentially across multiple segments
        while start < n:
            if thr_samples is None:
                thr_samples = new_threshold()
            cap = thr_samples - total
            if cap <= 0:
                flush()
                continue
            take = min(cap, n - start)
            if take <= 0:
                break
            buf.append(w[:, start:start + take])
            total += take
            start += take
            if total >= thr_samples:
                flush()
        # continue to next waveform (leftover handled by while loop)

    # tail
    if total >= min_len:
        flush()
    elif not cfg.drop_short_remainders and total > 0:
        flush(allow_short=True)
    return out
