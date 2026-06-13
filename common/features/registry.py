"""Generic feature extractor registry."""
from __future__ import annotations
from typing import Dict, Type, Callable, Optional

_REGISTRY: Dict[str, Type] = {}

__all__ = ["register_extractor", "get_extractor_class", "list_extractors"]

def register_extractor(name: str) -> Callable[[Type], Type]:
    def deco(cls: Type) -> Type:
        _REGISTRY[name] = cls
        return cls
    return deco

def get_extractor_class(name: str) -> Optional[Type]:
    return _REGISTRY.get(name)

def list_extractors():
    return sorted(_REGISTRY.keys())
