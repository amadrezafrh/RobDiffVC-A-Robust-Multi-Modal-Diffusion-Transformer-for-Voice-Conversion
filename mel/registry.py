"""Backward-compatible mel extractor registry proxy."""
from common.features.registry import register_extractor, get_extractor_class, list_extractors  # re-export

__all__ = ["register_extractor", "get_extractor_class", "list_extractors"]
