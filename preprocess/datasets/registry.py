"""Registry for dataset preprocessors (similar to mel/extractor registry)."""
from __future__ import annotations
from typing import Dict, Type, Callable, Optional

_REGISTRY: Dict[str, Type] = {}

__all__ = ["register_preprocessor", "get_preprocessor_class", "list_preprocessors"]

def register_preprocessor(name: str) -> Callable[[Type], Type]:
    def deco(cls: Type) -> Type:
        _REGISTRY[name] = cls
        return cls
    return deco


def get_preprocessor_class(name: str) -> Optional[Type]:
    return _REGISTRY.get(name)


def list_preprocessors():
    return sorted(_REGISTRY.keys())
