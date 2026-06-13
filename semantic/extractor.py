"""Unified semantic feature extractors (soft & discrete HuBERT).

Replaces legacy ``semantic/soft`` & ``semantic/discrete`` subpackages with two
registry‑based extractors compatible with the generic feature generation core.

Usage (via generic runner):
  python -m semantic.generation --config-name <cfg>  (Hydra wrapper)

Config block requirements (examples):

soft / continuous:
  semantic:
    name: soft
    type: continuous          # registry key
    sample_rate: 16000
    repository: "bshall/hubert:main"
    model_name: hubert_soft
    trust_repo: true
    output_dim: 256
    processing:
      n_process: 16

discrete:
  semantic:
    name: discrete_100
    type: discrete            # registry key
    sample_rate: 16000
    checkpoint_path: weights/hubert_base_ls960.pt
    kmeans_path: weights/km100.bin
    n_clusters: 100
    processing:
      n_process: 16

Both extractors return ``.npy`` files saved by the generic FeatureDumper:
  * continuous: float32 array (T, feat_dim)
  * discrete: int64 array (T,)

"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Union
import torch
import numpy as np
from omegaconf import DictConfig
import warnings
import logging

from common.features.base import FeatureExtractorBase
from common.features.registry import register_extractor
from common.audio import load_audio


# Silence PyTorch weight_norm deprecation spam (emitted by fairseq modules)
warnings.filterwarnings("ignore", message=".*torch.nn.utils.weight_norm.*")
# Silence fairseq/speechbrain (and related) logs aggressively at import time
for _lg in (
    "fairseq",
    "fairseq.models",
    "fairseq.tasks",
    "fairseq.models.hubert.hubert",
    "speechbrain",
    "hydra",
    "hydra._internal",
    "omegaconf",
):
    _logger = logging.getLogger(_lg)
    _logger.setLevel(logging.ERROR)
    _logger.propagate = False
    _logger.disabled = True
# Silence sklearn MiniBatchKMeans unpickle version warning
try:  # noqa: SIM105
    from sklearn.exceptions import InconsistentVersionWarning as _IVW
    warnings.filterwarnings("ignore", category=_IVW)
except Exception:  # pragma: no cover
    pass
# Silence fairseq/Hydra schema deprecation warnings (triggered by fairseq.load_model_ensemble_and_task)
warnings.filterwarnings(
    "ignore", category=UserWarning, module=r".*fairseq\.checkpoint_utils.*"
)
warnings.filterwarnings(
    "ignore",
    message=r"^\s*'config'.*validated against ConfigStore schema.*",
    category=UserWarning,
    module=r".*semantic\.extractor.*",
)
warnings.filterwarnings(
    "ignore",
    message=r"^\s*'config'.*deprecated in Hydra 1\.1.*",
    category=UserWarning,
    module=r".*semantic\.extractor.*",
)
warnings.filterwarnings(
    "ignore", message=r".*automatic_schema_matching.*", category=UserWarning
)

# ---------------------------------------------------------------------------
# Fairseq torch.load safety patch (argparse.Namespace pickling) – some public
# HuBERT checkpoints embed argparse.Namespace objects.
# ---------------------------------------------------------------------------
import torch.serialization as _ser  # noqa: E402
_ser.add_safe_globals([argparse.Namespace])  # allow loading older checkpoints
# Force legacy unpickling (weights_only=False) for fairseq checkpoints (PyTorch >=2.6 default changed)
if not getattr(torch.load, "_vc_patched", False):  # idempotent
    _orig_load = torch.load
    def _patched_load(*args, **kwargs):  # noqa: D401
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)
    _patched_load._vc_patched = True  # type: ignore[attr-defined]
    torch.load = _patched_load  # type: ignore[assignment]

# Extra runtime patch: some fairseq versions bind `compose` at import time.
# We override fairseq.dataclass.utils.compose to drop unsupported kwargs.

def _patch_fairseq_hydra_compose():
    try:
        import fairseq.dataclass.utils as fsu  # type: ignore
        try:
            from hydra import compose as _hc  # type: ignore
        except Exception:
            _hc = None
        try:
            from hydra.experimental import compose as _hec  # type: ignore
        except Exception:
            _hec = None
        def _compose_fix(*args, **kwargs):
            kwargs.pop("strict", None)
            if _hc is not None:
                return _hc(*args, **kwargs)
            if _hec is not None:
                return _hec(*args, **kwargs)
            raise RuntimeError("No Hydra compose available to patch fairseq")
        fsu.compose = _compose_fix  # type: ignore[attr-defined]
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Continuous (soft) HuBERT features
# ---------------------------------------------------------------------------
@register_extractor("continuous")
class SoftHuBERTExtractor(FeatureExtractorBase):
    """Continuous (soft) HuBERT feature extractor via torch.hub.

    Produces 256‑dimensional (time, feat) float32 features by calling
    ``hubert.units`` from the bshall/hubert repository.
    """
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = [
            "sample_rate", "repository", "model_name", "trust_repo", "output_dim"
        ]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing semantic config fields (soft): {missing}")
        super().__init__(name=getattr(config, "name", "soft"), sample_rate=config.sample_rate)
        self.repository = config.repository
        self.model_name = config.model_name
        self.trust_repo = bool(config.trust_repo)
        self.output_dim = int(config.output_dim)
        self._model: torch.nn.Module | None = None  # lazy loaded per process

    def _load_model(self) -> torch.nn.Module:
        if self._model is None:
            # Set torch.hub cache dir to ./weights/hubert under the original CWD (Hydra-aware)
            import os
            base_dir = Path(os.environ.get("HYDRA_ORIGINAL_CWD", str(Path.cwd())))
            hub_dir = base_dir / "weights" / "hubert"
            hub_dir.mkdir(parents=True, exist_ok=True)
            try:
                torch.hub.set_dir(str(hub_dir))
            except Exception:
                pass
            self._model = torch.hub.load(
                self.repository,
                self.model_name,
                trust_repo=self.trust_repo,
                verbose=False,
            ).to(self.device).eval()
        return self._model

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, T)
        assert waveform.dim() == 2 and waveform.size(0) == 1
        model = self._load_model()
        with torch.inference_mode():
            units = model.units(waveform.unsqueeze(0))  # (1, T, D)
        return units.squeeze(0).cpu().to(torch.float32)  # (T, D)

    def extract_file(self, audio_path: Union[str, Path]):  # override base
        wav, sr = load_audio(audio_path, target_sr=self.sample_rate, mono=True, dtype=torch.float32)
        wav = wav.to(self.device)
        return self.compute(wav)

# ---------------------------------------------------------------------------
# Discrete HuBERT + k‑means quantisation
# ---------------------------------------------------------------------------
@register_extractor("discrete")
class DiscreteHuBERTExtractor(FeatureExtractorBase):
    """Discrete HuBERT token extractor (fairseq checkpoint + k‑means).

    Returns int64 token ids shape (T,). Padding token (if used elsewhere)
    can be configured as ``n_clusters``.
    """
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = [
            "sample_rate", "checkpoint_path", "kmeans_path", "n_clusters"
        ]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing semantic config fields (discrete): {missing}")
        super().__init__(name=getattr(config, "name", "discrete"), sample_rate=config.sample_rate)
        base_dir = Path(getattr(config, "original_cwd", "."))
        self.checkpoint_path = Path(config.checkpoint_path)
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = base_dir / self.checkpoint_path
        self.kmeans_path = Path(config.kmeans_path)
        if not self.kmeans_path.is_absolute():
            self.kmeans_path = base_dir / self.kmeans_path
        self.n_clusters = int(config.n_clusters)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"HuBERT checkpoint not found: {self.checkpoint_path}")
        if not self.kmeans_path.exists():
            raise FileNotFoundError(f"k-means model not found: {self.kmeans_path}")
        self._model = None
        self._centroids: torch.Tensor | None = None

    def _load_model_and_task(self):
        if self._model is None:
            try:
                from fairseq import checkpoint_utils  # lazy import
                _patch_fairseq_hydra_compose()
                # Allowlist fairseq Dictionary class for safe globals if needed
                try:  # noqa: SIM105
                    from fairseq.data.dictionary import Dictionary as _FSDict
                    from torch.serialization import add_safe_globals as _add_safe
                    _add_safe([_FSDict])
                except Exception:  # pragma: no cover
                    pass
            except ImportError as e:  # noqa: BLE001
                raise ImportError("fairseq not installed – required for discrete HuBERT") from e
            # Suppress Hydra schema deprecation UserWarnings emitted inside fairseq
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([str(self.checkpoint_path)])
            self._model = models[0].to(self.device).eval()
        return self._model

    def _load_centroids(self) -> torch.Tensor:
        if self._centroids is None:
            path = self.kmeans_path
            # If user already supplied a .npy centroid file, load directly (shape K,D)
            if path.suffix == ".npy":
                arr = np.load(path)
                self._centroids = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
                return self._centroids
            # Derive cached npy path alongside original joblib (km100.bin -> km100_centroids.npy)
            cached_npy = path.with_name(path.stem + "_centroids.npy")
            if cached_npy.exists():
                arr = np.load(cached_npy)
                self._centroids = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
                return self._centroids
            # Fallback: load joblib (may raise sklearn version warning), then persist .npy for future runs
            import joblib  # lazy import
            km = joblib.load(str(path))
            arr = getattr(km, "cluster_centers_", None)
            if arr is None:
                raise AttributeError("Loaded k-means object missing cluster_centers_")
            np.save(cached_npy, arr)
            self._centroids = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        return self._centroids

    def _extract_features(self, wav: torch.Tensor) -> torch.Tensor:
        model = self._load_model_and_task()
        with torch.no_grad():
            feat, _ = model.extract_features(wav, mask=False)  # (1, T, 768)
        return feat.squeeze(0)  # (T, 768)

    def _quantize(self, features: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        # Squared L2 distance: ||x||^2 - 2 x.c + ||c||^2
        d = (
            features.pow(2).sum(1, keepdim=True)
            - 2 * features @ centroids.T
            + centroids.pow(2).sum(1).unsqueeze(0)
        )
        return d.argmin(dim=1)  # (T,)

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, T)
        assert waveform.dim() == 2 and waveform.size(0) == 1
        features = self._extract_features(waveform)
        centroids = self._load_centroids()
        units = self._quantize(features, centroids)
        return units.cpu().to(torch.int64)

    def extract_file(self, audio_path: Union[str, Path]):
        wav, sr = load_audio(audio_path, target_sr=self.sample_rate, mono=True, dtype=torch.float32)
        wav = wav.to(self.device)
        return self.compute(wav)

# ---------------------------------------------------------------------------
# KMeans-quantized HuBERT using centroids produced by our trainer
# ---------------------------------------------------------------------------
@register_extractor("kmeans")
class KMeansQuantizedHuBERTExtractor(FeatureExtractorBase):
    """HuBERT token extractor using k-means centroids (.npy) you provide.

    Required semantic config fields:
      - sample_rate
      - checkpoint_path (fairseq HuBERT)
      - clusters_path (path to centroids .npy, e.g. exp/kmeans/hubertL9_k128.npy)
      - layer (HuBERT output layer to extract)
      - n_clusters (for sanity checks / downstream metadata)
    """
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = ["sample_rate", "checkpoint_path", "clusters_path", "layer", "n_clusters"]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing semantic config fields (kmeans): {missing}")
        super().__init__(name=getattr(config, "name", "kmeans"), sample_rate=config.sample_rate)
        base_dir = Path(getattr(config, "original_cwd", "."))
        # Fixed, explicit configuration (no name inference, no kmeans section)
        self.layer = int(config.layer)
        self.n_clusters = int(config.n_clusters)
        # HuBERT checkpoint
        self.checkpoint_path = Path(config.checkpoint_path)
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = base_dir / self.checkpoint_path
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"HuBERT checkpoint not found: {self.checkpoint_path}")
        # Centroids (.npy) provided directly by clusters_path
        self.centroids_file = Path(config.clusters_path)
        if not self.centroids_file.is_absolute():
            self.centroids_file = base_dir / self.centroids_file
        if self.centroids_file.suffix != ".npy":
            raise ValueError(f"clusters_path must be a .npy file, got: {self.centroids_file}")
        if not self.centroids_file.exists():
            raise FileNotFoundError(f"Centroids file not found: {self.centroids_file}")
        self._model = None
        self._centroids: torch.Tensor | None = None

    def _load_model_and_task(self):
        if self._model is None:
            try:
                from fairseq import checkpoint_utils  # lazy import
                _patch_fairseq_hydra_compose()
                try:  # noqa: SIM105
                    from fairseq.data.dictionary import Dictionary as _FSDict
                    from torch.serialization import add_safe_globals as _add_safe
                    _add_safe([_FSDict])
                except Exception:  # pragma: no cover
                    pass
            except ImportError as e:  # noqa: BLE001
                raise ImportError("fairseq not installed – required for HuBERT") from e
            # Suppress Hydra schema deprecation UserWarnings emitted inside fairseq
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([str(self.checkpoint_path)])
            self._model = models[0].to(self.device).eval()
        return self._model

    def _extract_features(self, wav: torch.Tensor) -> torch.Tensor:
        model = self._load_model_and_task()
        with torch.no_grad():
            feat, _ = model.extract_features(wav, mask=False, output_layer=self.layer)  # (1, T, C)
        return feat.squeeze(0)  # (T, C)

    def _load_centroids(self) -> torch.Tensor:
        if self._centroids is None:
            arr = np.load(self.centroids_file)
            if arr.ndim != 2:
                raise ValueError(f"clusters_path must be 2D (K,D), got shape {arr.shape}")
            if int(arr.shape[0]) != int(self.n_clusters):
                raise ValueError(f"n_clusters mismatch: config={self.n_clusters} file_rows={arr.shape[0]}")
            self._centroids = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        return self._centroids

    def _quantize(self, features: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        # Squared L2 distance: ||x||^2 - 2 x.c + ||c||^2
        d = (
            features.pow(2).sum(1, keepdim=True)
            - 2 * features @ centroids.T
            + centroids.pow(2).sum(1).unsqueeze(0)
        )
        return d.argmin(dim=1)  # (T,)

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, T)
        assert waveform.dim() == 2 and waveform.size(0) == 1
        features = self._extract_features(waveform)
        centroids = self._load_centroids()
        units = self._quantize(features, centroids)
        return units.cpu().to(torch.int64)

    def extract_file(self, audio_path: Union[str, Path]):  # override base
        wav, sr = load_audio(audio_path, target_sr=self.sample_rate, mono=True, dtype=torch.float32)
        wav = wav.to(self.device)
        return self.compute(wav)

# ---------------------------------------------------------------------------
# Raw HuBERT frame embeddings
# ---------------------------------------------------------------------------
@register_extractor("raw_hubert")
class RawHuBERTExtractor(FeatureExtractorBase):
    """Raw HuBERT frame embedding extractor (fairseq checkpoint, no k-means).

    Outputs float32 tensor (T, C) where C is the HuBERT encoder embedding dim (e.g. 768).
    Required config fields:
      sample_rate, checkpoint_path
    Optional:
      layer (int, default last) – future extension (currently uses last hidden layer)
    """
    suffix = ".npy"

    def __init__(self, config: DictConfig):
        self.config = config
        required = ["sample_rate", "checkpoint_path"]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing semantic config fields (raw_hubert): {missing}")
        super().__init__(name=getattr(config, "name", "raw_hubert"), sample_rate=config.sample_rate)
        base_dir = Path(getattr(config, "original_cwd", "."))
        self.checkpoint_path = Path(config.checkpoint_path)
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = base_dir / self.checkpoint_path
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"HuBERT checkpoint not found: {self.checkpoint_path}")
        self._model = None

    def _load_model_and_task(self):
        if self._model is None:
            try:
                from fairseq import checkpoint_utils  # lazy import
                _patch_fairseq_hydra_compose()
                try:  # noqa: SIM105
                    from fairseq.data.dictionary import Dictionary as _FSDict
                    from torch.serialization import add_safe_globals as _add_safe
                    _add_safe([_FSDict])
                except Exception:  # pragma: no cover
                    pass
            except ImportError as e:  # noqa: BLE001
                raise ImportError("fairseq not installed – required for raw HuBERT") from e
            # Suppress Hydra schema deprecation UserWarnings emitted inside fairseq
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([str(self.checkpoint_path)])
            self._model = models[0].to(self.device).eval()
        return self._model

    def _extract_features(self, wav: torch.Tensor) -> torch.Tensor:
        model = self._load_model_and_task()
        with torch.no_grad():
            feat, _ = model.extract_features(wav, mask=False, output_layer=self.config.layer)  # (1, T, C)
        return feat.squeeze(0)  # (T, C)

    def compute(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, T)
        assert waveform.dim() == 2 and waveform.size(0) == 1
        features = self._extract_features(waveform)
        return features.cpu().to(torch.float32)

    def extract_file(self, audio_path: Union[str, Path]):
        wav, sr = load_audio(audio_path, target_sr=self.sample_rate, mono=True, dtype=torch.float32)
        wav = wav.to(self.device)
        return self.compute(wav)

__all__ = [
    "SoftHuBERTExtractor",
    "DiscreteHuBERTExtractor",
    "KMeansQuantizedHuBERTExtractor",
    "RawHuBERTExtractor",
]
