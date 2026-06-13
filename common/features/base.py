"""Generic feature extraction base classes.

Defines a minimal interface used by generic dumping / generation utilities
(shared across mel, semantic, etc.).
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union, Iterable, Any
import torch
from .dumper import FeatureDumper
from common.audio import load_audio as _load_audio


class FeatureExtractorBase(ABC):
    """Abstract base for all feature extractors.

    Subclasses must implement ``extract_file`` returning a torch.Tensor or
    numpy.ndarray. Persisted suffix (e.g. .npy) can be overridden.
    """
    suffix: str = ".npy"

    def __init__(self, name: str, sample_rate: int):
        self.name = name
        self.sample_rate = sample_rate
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def extract_file(self, audio_path: Union[str, Path]) -> Any:  # Tensor | ndarray
        raise NotImplementedError

    def batch(self, audio_paths: Iterable[Union[str, Path]], output_dir: Union[str, Path]):
        FeatureDumper(self).dump(audio_paths, output_dir)

    def load_audio(self, audio_path: Union[str, Path]) -> torch.Tensor:
        wav, _ = _load_audio(audio_path, target_sr=self.sample_rate, mono=True, dtype=torch.float32)
        return wav.squeeze(0)

    def to(self, device: torch.device):
        self.device = device
        return self

    # Backward compat helpers (mel module expects extract_single)
    def extract_single(self, audio_path: Union[str, Path]):  # pragma: no cover
        return self.extract_file(audio_path)
