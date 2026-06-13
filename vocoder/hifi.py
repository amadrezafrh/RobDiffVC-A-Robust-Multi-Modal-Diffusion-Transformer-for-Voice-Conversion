from __future__ import annotations
from typing import Optional
import torch

from .base import BaseVocoder

class HifiVocoder(BaseVocoder):
    """HiFiGAN wrapper expecting 128-mel at 16kHz.

    Uses local vocoder.hifigan implementation and weights/hifi.pt by default.
    """
    def __init__(self, checkpoint: str = "weights/hifi.pt", device: Optional[str] = None):
        super().__init__(sample_rate=16000, n_mels=128, device=device)
        from .hifigan.generator import HifiganGenerator  # lazy import local copy
        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
        self.model = HifiganGenerator().to(self.device)
        ckpt = torch.load(checkpoint, map_location=self.device)
        consume_prefix_in_state_dict_if_present(ckpt["generator"]["model"], "module.")
        self.model.load_state_dict(ckpt["generator"]["model"])
        self.model.eval()

    @torch.no_grad()
    def generate(self, mel):
        m = self._ensure_batch_mel(mel)  # (B, 128, T)
        with torch.no_grad():
            wav = self.model(m).squeeze(0).detach().cpu()
        return wav
