"""
Final mel-spectrogram extractor (strict version).
"""

import torch
import torchaudio.transforms as transforms
from pathlib import Path
from typing import Union
from omegaconf import DictConfig

from common.features.registry import register_extractor
from common.features.base import FeatureExtractorBase


@register_extractor("mel_spectrogram")
class MelSpectrogramExtractor(FeatureExtractorBase):
    """Strict configurable mel-spectrogram extractor (no hidden defaults)."""
    
    def __init__(self, config: DictConfig):
        """
        Initialize mel extractor with configuration.
        
        Args:
            config: Configuration containing mel parameters
        """
        self.config = config
        FeatureExtractorBase.__init__(self, name=getattr(config, 'name', 'mel'), sample_rate=config.sample_rate)
        required = [
            'sample_rate','n_fft','win_length','hop_length','n_mels',
            'f_min','f_max','power','center','norm','mel_scale',
            'use_log','log_clamp_min'
        ]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing mel config fields: {missing}")
        self.use_log = bool(config.use_log)
        self.log_clamp_min = float(config.log_clamp_min)
        self.mel_transform = transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            f_min=config.f_min,
            f_max=config.f_max,
            n_mels=config.n_mels,
            power=config.power,
            center=config.center,
            norm=config.norm,
            mel_scale=config.mel_scale,
        ).to(self.device)
    
    def to(self, device: torch.device):  # type: ignore[override]
        super().to(device)
        self.mel_transform = self.mel_transform.to(self.device)
        return self
    
    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute mel-spectrogram from an in-memory waveform.

        Args:
            waveform: 1D tensor (samples,) or 2D (1, samples) at target sample rate.
        Returns:
            Mel-spectrogram (n_mels, frames) on CPU (float32).
        Raises:
            ValueError: If waveform shorter than n_fft (must be pre-padded upstream).
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, T)
        assert waveform.dim() == 2 and waveform.size(0) == 1, "waveform must be (T,) or (1,T)"
        if waveform.size(-1) < self.config.n_fft:
            raise ValueError(
                f"Waveform length {waveform.size(-1)} < n_fft {self.config.n_fft}; pad prior to compute()."
            )
        waveform = waveform.to(self.device)
        with torch.no_grad():
            mel = self.mel_transform(waveform)  # (1, n_mels, frames)
            if self.use_log:
                mel = torch.log(torch.clamp(mel, min=self.log_clamp_min))
        return mel.squeeze(0).to(torch.float32)
    
    def compute_stream(self, waveform: torch.Tensor, chunk_size_samples: int, overlap_samples: int | None = None):
        """Stream mel chunks from a long waveform.

        Raises:
            ValueError: If initial waveform shorter than n_fft.
        """
        if waveform.dim() == 2:
            waveform = waveform.squeeze(0)
        assert waveform.dim() == 1, "waveform must be 1D or (1,T)"
        if waveform.size(0) < self.config.n_fft:
            raise ValueError(
                f"Waveform length {waveform.size(0)} < n_fft {self.config.n_fft}; pad prior to streaming."
            )
        T = waveform.size(0)
        if overlap_samples is None:
            overlap_samples = int(self.config.n_fft - self.config.hop_length)
        pos = 0
        tail = torch.empty(0, dtype=waveform.dtype)
        while pos < T:
            end = min(pos + chunk_size_samples, T)
            current = waveform[pos:end]
            window = torch.cat([tail, current], dim=0) if tail.numel() > 0 else current
            if window.size(0) < self.config.n_fft:
                # Need more samples; extend position and continue
                pos = end
                tail = window  # accumulate until big enough
                continue
            yield self.compute(window)
            if overlap_samples > 0:
                take = min(overlap_samples, window.size(0))
                tail = window[-take:]
            else:
                tail = torch.empty(0, dtype=waveform.dtype)
            pos = end
    
    def analyze(self, mel: torch.Tensor) -> dict:
        """Return diagnostic statistics for a mel-spectrogram.

        Args:
            mel: Tensor (n_mels, frames)
        Returns:
            Dict with frame count, duration (s), and simple energy stats.
        """
        if mel.dim() != 2:
            raise ValueError("mel must be 2D (n_mels, frames)")
        n_mels, frames = mel.shape
        hop = self.config.hop_length
        sr = self.config.sample_rate
        duration_s = frames * hop / sr
        frame_energy = mel.exp() if self.use_log else mel
        frame_energy = frame_energy.mean(dim=0)
        energy_mean = float(frame_energy.mean().item())
        energy_std = float(frame_energy.std(unbiased=False).item())
        energy_min = float(frame_energy.min().item())
        energy_max = float(frame_energy.max().item())
        return {
            "n_mels": n_mels,
            "frames": frames,
            "duration_s": duration_s,
            "energy_mean": energy_mean,
            "energy_std": energy_std,
            "energy_min": energy_min,
            "energy_max": energy_max,
        }
    
    def extract_file(self, audio_path: Union[str, Path]):
        """Extract mel-spectrogram from single audio file (IO wrapper over compute). Returns [B, T, C]."""
        wav = self.load_audio(audio_path)  # (samples,)
        return self.compute(wav)
