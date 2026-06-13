from __future__ import annotations
from typing import Literal, Optional
from omegaconf import DictConfig

from .hifi import HifiVocoder
from .vocos import VocosVocoder

def create_vocoder(cfg: DictConfig, device: Optional[str] = None):
    voc = str(getattr(cfg.mel, 'name', 'hifigan')).lower()
    if voc in ('hifigan', 'hifi', 'hifigan16k'):
        ckpt = getattr(cfg.mel, 'vocoder_checkpoint', 'weights/hifi.pt')
        return HifiVocoder(ckpt, device)
    if voc in ('vocos', 'f5', 'f5_vocos', 'vocos24k'):
        return VocosVocoder(device)
    raise ValueError(f"Unknown vocoder in cfg.mel.vocoder={cfg.mel.vocoder}")
