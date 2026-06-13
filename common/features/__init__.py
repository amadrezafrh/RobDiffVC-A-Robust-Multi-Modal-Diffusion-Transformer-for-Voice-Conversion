"""Generic feature extraction package (registry, base, dumper).

Exports are provided lazily to avoid importing heavy deps (torch/torchaudio)
until actually needed.
"""

__all__ = [
    "FeatureExtractorBase",
    "register_extractor",
    "get_extractor_class",
    "list_extractors",
    "FeatureDumper",
]


def __getattr__(name):  # PEP 562 lazy attribute access
    if name == "FeatureExtractorBase":
        from .base import FeatureExtractorBase

        return FeatureExtractorBase
    if name in ("register_extractor", "get_extractor_class", "list_extractors"):
        from . import registry as _reg

        return getattr(_reg, name)
    if name == "FeatureDumper":
        from .dumper import FeatureDumper

        return FeatureDumper
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
