from __future__ import annotations
from typing import Optional, Union
import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]

class BaseVocoder:
    """Abstract vocoder interface: decode mel -> waveform."""
    sample_rate: int
    n_mels: int

    def __init__(self, sample_rate: int, n_mels: int, device: Optional[str] = None) -> None:
        self.sample_rate = int(sample_rate)
        self.n_mels = int(n_mels)
        self.device = torch.device(device) if device else torch.device('cpu')

    def to(self, device: str) -> 'BaseVocoder':
        self.device = torch.device(device)
        return self

    def _ensure_batch_mel(self, mel: ArrayLike) -> torch.Tensor:
        # Expect (B, n_mels, T). Accept (n_mels, T) or (T, n_mels) too.
        if isinstance(mel, np.ndarray):
            mel = torch.from_numpy(mel)
        if mel.dim() == 2:
            if mel.shape[0] == self.n_mels:
                mel = mel.unsqueeze(0)
            elif mel.shape[1] == self.n_mels:
                mel = mel.transpose(0, 1).unsqueeze(0)
            else:
                raise ValueError(f"Mel shape {tuple(mel.shape)} doesn't match n_mels={self.n_mels}")
        elif mel.dim() == 3:
            if mel.shape[1] != self.n_mels and mel.shape[2] == self.n_mels:
                mel = mel.transpose(1, 2)
        else:
            raise ValueError(f"Unsupported mel ndim={mel.dim()}, expected 2 or 3")
        return mel.to(self.device, dtype=torch.float32)

    def generate(self, mel: ArrayLike) -> torch.Tensor:
        """Return 1D waveform tensor at sample_rate. To be implemented by subclasses."""
        raise NotImplementedError
