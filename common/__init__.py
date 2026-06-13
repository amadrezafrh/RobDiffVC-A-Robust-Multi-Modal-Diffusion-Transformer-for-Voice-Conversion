"""Common shared utilities for the voice conversion project.

Modules here are domain-agnostic and may be imported by mel, semantic,
preprocess, acoustic, vocoder, and inference packages without causing
circular dependencies.

Submodules:
- audio: audio loading / normalization helpers
- files: filesystem traversal utilities
- parallel: simple splitting & future parallel helpers
- features: generic feature extraction helpers
"""

__all__ = ["audio", "files", "parallel", "features"]

# Lazy-load submodules to avoid pulling heavy deps (e.g., torch/torchaudio) on import
def __getattr__(name):  # PEP 562
    if name in __all__:
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
