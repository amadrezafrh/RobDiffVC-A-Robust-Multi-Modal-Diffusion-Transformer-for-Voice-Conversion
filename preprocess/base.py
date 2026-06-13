"""
Base classes for dataset preprocessing.

Provides abstract interface for dataset-specific preprocessing implementations.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Union
import torchaudio
import torch
from omegaconf import DictConfig


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


class DatasetPreprocessorBase(ABC):
    """Abstract base class for dataset preprocessors."""
    
    def __init__(self, config: DictConfig):
        """Initialize preprocessor with configuration."""
        self.config = config
        self.sample_rate = int(config.dataset.sample_rate)
        self.min_duration = float(config.dataset.min_length)
        self.max_duration = float(config.dataset.max_length)
    
    @abstractmethod
    def preprocess_dataset(self, input_dir: Union[str, Path], 
                          output_dir: Union[str, Path]) -> None:
        """Preprocess dataset from input directory to output directory."""
        pass

    # ---------- Hooks for dataset-specific logic ---------- #
    def get_speaker_id(self, audio_path: Path) -> Optional[str]:
        """Return speaker id from filename/path if detectable; else None."""
        return None

    # ---------- IO helpers ---------- #
    def load_audio(self, audio_path: Union[str, Path]) -> torch.Tensor:
        waveform, sr = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        return waveform
    
    def get_duration(self, waveform: torch.Tensor) -> float:
        return waveform.size(1) / self.sample_rate
    
    def validate_duration(self, duration: float) -> bool:
        return self.min_duration <= duration <= self.max_duration

    # ---------- Structure and path helpers ---------- #
    def ensure_structure(self, raw_dir: Path) -> tuple[Path, Path]:
        # Lazy import to avoid resolver issues
        try:
            from .strategies.structure import ensure_wavs_tree  # type: ignore
        except Exception:
            from preprocess.strategies.structure import ensure_wavs_tree  # type: ignore
        p = self.config.dataset.prepare
        return ensure_wavs_tree(
            raw_dir=raw_dir,
            train_subdir=p.subdirs.train,
            dev_subdir=p.subdirs.dev,
            move_mode=p.move_mode,
            split_cfg=dict(p.split),
            get_speaker_id=(self.get_speaker_id if p.split.impl == "random_speaker" else None),
        )

    def ensure_selection(self, raw_dir: Path) -> tuple[list[Path], list[Path]]:
        # Lazy imports
        try:
            from .strategies.structure import select_split_files  # type: ignore
        except Exception:
            from preprocess.strategies.structure import select_split_files  # type: ignore
        p = self.config.dataset.prepare
        train_files, dev_files = select_split_files(
            raw_dir=raw_dir,
            train_subdir=p.subdirs.train,
            dev_subdir=p.subdirs.dev,
            split_cfg=dict(p.split),
            get_speaker_id=(self.get_speaker_id if p.split.impl == "random_speaker" else None),
        )
        return train_files, dev_files

    def mirror_output_path(self, input_file: Path, split_dir: Path, processed_dir: Path, suffix: str = "") -> Path:
        """Mirror relative subdirectories from split_dir into processed_dir under same split."""
        rel = input_file.relative_to(split_dir)
        out_split_dir = processed_dir / split_dir.name / rel.parent
        _ensure_dir(out_split_dir)
        name = rel.stem
        if suffix:
            name = f"{name}_{suffix}"
        return out_split_dir / f"{name}.wav"

    # ---------- Strategy selector ---------- #
    def _length_cfg(self):
        # Lazy import
        try:
            from .strategies.length_fix import LengthConfig  # type: ignore
        except Exception:
            from preprocess.strategies.length_fix import LengthConfig  # type: ignore
        lf = self.config.dataset.length_fix
        p = lf.params
        return LengthConfig(
            min_sec=float(self.min_duration),
            max_sec=float(self.max_duration),
            sample_rate=int(self.sample_rate),
            split_long_audio=bool(p.split_long_audio),
            drop_short_remainders=bool(p.drop_short_remainders),
            concat_target=str(p.concat_target),
            fixed_target_sec=(None if p.fixed_target_sec in (None, "null") else float(p.fixed_target_sec)),
        )

    def apply_length_fix(self, waveforms: List[torch.Tensor]) -> List[torch.Tensor]:
        # Lazy import
        try:
            from .strategies.length_fix import cut_strategy, ignore_strategy, concat_stream  # type: ignore
        except Exception:
            from preprocess.strategies.length_fix import cut_strategy, ignore_strategy, concat_stream  # type: ignore
        impl = str(self.config.dataset.length_fix.impl)
        cfg = self._length_cfg()
        if impl == "cut":
            outs: List[torch.Tensor] = []
            for w in waveforms:
                outs.extend(cut_strategy(w, cfg))
            return outs
        if impl == "ignore":
            outs = []
            for w in waveforms:
                outs.extend(ignore_strategy(w, cfg))
            return outs
        # default concat
        return concat_stream(waveforms, cfg)
