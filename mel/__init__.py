"""Mel feature extraction package.

High‑level interface:
  * ``MelSpectrogramExtractor`` – strict, configurable mel extraction
  * Registry helpers (``register_extractor``, ``get_extractor_class``) – for
    adding alternative mel implementations.
  * ``FeatureDumper`` – persistence utility shared across feature groups.

The actual multiprocessing / generation orchestration lives in
``common.features.generate.run_feature_generation`` – invoked by the
Hydra wrapper ``mel.generation``.
"""

from .extractor import MelSpectrogramExtractor
from .registry import register_extractor, list_extractors, get_extractor_class

__all__ = [
    "MelSpectrogramExtractor",
    "register_extractor",
    "list_extractors",
    "get_extractor_class",
]
