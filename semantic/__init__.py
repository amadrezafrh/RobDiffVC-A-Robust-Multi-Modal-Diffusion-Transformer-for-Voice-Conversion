"""
Semantic feature extraction package.

Unified registry‑based HuBERT semantic extractors (continuous & discrete).
Uses the shared feature generation core in ``common.features.generate``.
"""

# from .extractor import SoftHuBERTExtractor, DiscreteHuBERTExtractor
from common.features.registry import register_extractor, list_extractors, get_extractor_class

__all__ = [
    # "SoftHuBERTExtractor",
    # "DiscreteHuBERTExtractor",
    "register_extractor",
    "list_extractors",
    "get_extractor_class",
]
