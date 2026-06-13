"""
ECAPA-TDNN timbre frame extractor (asp.tdnn, frame-level 128-ch) with generic interface.

Registers under the common extractor registry so it can be dispatched by
common.features.generate like mel/semantic.
"""
from __future__ import annotations
from pathlib import Path
from typing import Union
import weakref

import numpy as np
import torch
from omegaconf import DictConfig

from common.features.base import FeatureExtractorBase
from common.features.registry import register_extractor

# Minimal dependencies required for ECAPA
from speechbrain.inference.speaker import EncoderClassifier


@register_extractor("ecapa_tdnn")
class ECAPATimbreExtractor(FeatureExtractorBase):
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = ["sample_rate", "output_dim"]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing timbre config fields: {missing}")

        super().__init__(name=getattr(config, "name", "ecapa"), sample_rate=config.sample_rate)

        self._captured = None
        self._hook = None
        self.classifier = None

        self._build_classifier()
        # Expect 128 for asp.tdnn; keep config override if provided
        self.output_dim = int(getattr(config, "output_dim", 128))

    # ---------- lifecycle ----------

    def _build_classifier(self) -> None:
        """Create the classifier, move to device, register exactly one hook."""
        self._remove_hook()
        if self.classifier is not None:
            try:
                del self.classifier
            except Exception:
                pass
            self.classifier = None

        # Resolve save dir relative to original CWD (Hydra-aware) or current cwd
        import os
        base_dir = Path(os.environ.get("HYDRA_ORIGINAL_CWD", str(Path.cwd())))
        save_dir = base_dir / "weights" / "ecapa"
        save_dir.mkdir(parents=True, exist_ok=True)

        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": str(self.device)},
            savedir=str(save_dir),
        ).eval()

        try:
            self.classifier.to(self.device)
        except Exception:
            pass

        self._register_hook()

    def _register_hook(self) -> None:
        """Attach a single hook on asp.tdnn OUTPUT; remove any existing one first."""
        self._remove_hook()

        weak_self = weakref.ref(self)

        def _grab_asp_tdnn(module, inputs, outputs):
            # outputs is the tdnn feature map, typically [B, 128, T]
            s = weak_self()
            if s is None:
                return

            def _first_tensor(x):
                if isinstance(x, torch.Tensor):
                    return x
                if isinstance(x, (list, tuple)):
                    for y in x:
                        z = _first_tensor(y)
                        if z is not None:
                            return z
                if isinstance(x, dict):
                    for y in x.values():
                        z = _first_tensor(y)
                        if z is not None:
                            return z
                return None

            out = _first_tensor(outputs)
            if out is not None and isinstance(out, torch.Tensor):
                s._captured = out.detach()

        # Hook the asp.tdnn block (not the ASP module itself)
        self._hook = self.classifier.mods.embedding_model.asp.tdnn.register_forward_hook(
            _grab_asp_tdnn
        )

    def _remove_hook(self) -> None:
        h = getattr(self, "_hook", None)
        if h is not None:
            try:
                h.remove()
            except Exception:
                pass
        self._hook = None

    def close(self) -> None:
        """Explicit cleanup to avoid relying on __del__."""
        self._remove_hook()
        try:
            if self.classifier is not None:
                del self.classifier
        except Exception:
            pass
        self.classifier = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---------- public API ----------

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        """Returns frame-level asp.tdnn features as [B, T, C]."""
        if waveform.dim() == 2:
            wav = waveform.to(self.device)  # [B, T]
        elif waveform.dim() == 1:
            wav = waveform.unsqueeze(0).to(self.device)  # [1, T]
        else:
            raise AssertionError("waveform must be 1D or 2D (B,T)")

        # Reset capture so a missing hook is obvious
        self._captured = None

        with torch.no_grad():
            _ = self.classifier.encode_batch(wav)     # triggers hooks

        x = self._captured  # expect [B, C, T] on device
        self._captured = None
        assert x is not None, "ECAPA hook didn't capture asp.tdnn features."

        # Ensure expected dims and update output_dim if different
        if x.dim() != 3:
            raise RuntimeError(f"asp.tdnn hook returned tensor with dim {x.dim()}, expected 3.")
        B, C, T = x.shape
        if C != self.output_dim:
            # Keep things flexible; auto-sync to actual channel count
            self.output_dim = int(C)

        frames = x.permute(0, 2, 1).contiguous().to(torch.float32)  # [B, T, C]
        return frames

    def extract_file(self, audio_path: Union[str, Path]):
        wav = self.load_audio(audio_path)  # (samples,)
        return self.compute(wav)

    def to(self, device: torch.device):
        # Move base attributes first (sets self.device)
        super().to(device)

        # Try to move the existing classifier; if that fails, rebuild cleanly.
        try:
            if self.classifier is not None:
                self.classifier.to(self.device)
            # Ensure *exactly one* hook is attached
            self._register_hook()
        except Exception:
            self._build_classifier()

        return self

    def feature_dim(self) -> int:
        return int(self.output_dim)


@register_extractor("ecapa_kmeans")
class ECAPAKMeansTimbreExtractor(FeatureExtractorBase):
    """Quantize ECAPA-TDNN frame embeddings with KMeans centroids.

    Required timbre config fields:
      - sample_rate
      - clusters_path (path to centroids .npy, shape (K, D))
      - n_clusters (int)
    Optional (ignored by quantizer but may be present for consistency):
      - model_source, checkpoint_path
      - output_dim (used by inner ECAPA extractor; defaults to 128)
    """
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = ["sample_rate", "clusters_path", "n_clusters"]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing timbre config fields (ecapa_kmeans): {missing}")

        super().__init__(name=getattr(config, "name", "ecapa_kmeans"), sample_rate=config.sample_rate)

        # Resolve centroids path relative to original Hydra CWD when provided
        base_dir = Path(getattr(config, "original_cwd", "."))
        self.centroids_file = Path(config.clusters_path)
        if not self.centroids_file.is_absolute():
            self.centroids_file = base_dir / self.centroids_file
        if self.centroids_file.suffix != ".npy":
            raise ValueError(f"clusters_path must be a .npy file, got: {self.centroids_file}")
        if not self.centroids_file.exists():
            raise FileNotFoundError(f"Centroids file not found: {self.centroids_file}")

        self.n_clusters = int(config.n_clusters)
        self._centroids: torch.Tensor | None = None

        # Inner ECAPA feature extractor (frame-level embeddings)
        self._ecapa = ECAPATimbreExtractor(config)
        try:
            self._ecapa.to(self.device)
        except Exception:
            pass

    # ---------- internal helpers ----------

    def _load_centroids(self) -> torch.Tensor:
        if self._centroids is None:
            arr = np.load(self.centroids_file)
            if arr.ndim != 2:
                raise ValueError(f"clusters_path must be 2D (K,D), got shape {arr.shape}")
            if int(arr.shape[0]) != int(self.n_clusters):
                raise ValueError(
                    f"n_clusters mismatch: config={self.n_clusters} file_rows={arr.shape[0]}"
                )
            self._centroids = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        return self._centroids

    @staticmethod
    def _quantize(features: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        """Squared L2 nearest-centroid assignment.

        features: (T, C) float32
        centroids: (K, C) float32
        returns: (T,) int64
        """
        if features.size(-1) != centroids.size(-1):
            raise ValueError(
                f"Feature/centroid dim mismatch: featC={features.size(-1)} vs centC={centroids.size(-1)}"
            )
        d = (
            features.pow(2).sum(1, keepdim=True)
            - 2 * features @ centroids.T
            + centroids.pow(2).sum(1).unsqueeze(0)
        )
        return d.argmin(dim=1)

    # ---------- public API ----------

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        # Delegate frame embedding extraction to ECAPA
        frames = self._ecapa.compute(waveform)  # [B, T, C] (B may be 1)
        if frames.dim() == 3 and frames.size(0) == 1:
            frames = frames.squeeze(0)  # [T, C]
        if frames.dim() != 2:
            raise RuntimeError(f"Unexpected ECAPA output shape: {tuple(frames.shape)}")
        centroids = self._load_centroids()
        tokens = self._quantize(frames.to(self.device), centroids)
        return tokens.to(torch.int64).cpu()

    def extract_file(self, audio_path: Union[str, Path]):
        wav = self.load_audio(audio_path)
        wav = wav.to(self.device)
        return self.compute(wav)

    def to(self, device: torch.device):
        super().to(device)
        try:
            self._ecapa.to(self.device)
        except Exception:
            pass
        if self._centroids is not None:
            self._centroids = self._centroids.to(self.device)
        return self

    def close(self) -> None:
        try:
            if self._ecapa is not None:
                self._ecapa.close()
        except Exception:
            pass
        self._ecapa = None
        self._centroids = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def feature_dim(self) -> int:
        # Discrete tokens, but expose number of clusters for metadata if needed
        return int(self.n_clusters)
