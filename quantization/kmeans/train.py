#!/usr/bin/env python3
"""Compatibility wrapper for modular KMeans training.

This file previously contained a monolithic KMeans training implementation.
The logic has been refactored into the modular package `quantization.kmeans.modules`:
    quantization/kmeans/modules/data.py          (I/O & iteration)
    quantization/kmeans/modules/sampling.py      (counting & reservoir sampling)
    quantization/kmeans/modules/logging_utils.py (aligned logging helpers)
    quantization/kmeans/modules/trainer.py       (orchestration + sklearn MiniBatchKMeans)

Any existing code doing `from quantization.kmeans import KMeansTrainer, run_kmeans`
continues to work unchanged via this thin wrapper.
"""
from __future__ import annotations
import logging
import hydra
from omegaconf import DictConfig

# Re‑export the implementations from the new modules package
try:
    # When executed as package (python -m ...)
    from .modules.trainer import KMeansTrainer, run_kmeans as _run_kmeans_mod
except Exception:  # pragma: no cover - direct script execution fallback
    import sys, pathlib
    root = pathlib.Path(__file__).resolve().parents[2]  # project root
    if str(root) not in sys.path:
        sys.path.append(str(root))
    from quantization.kmeans.modules.trainer import KMeansTrainer, run_kmeans as _run_kmeans_mod

__all__ = ["KMeansTrainer", "run_kmeans", "main"]


def run_kmeans(cfg: DictConfig) -> None:  # backward compatibility entry
    _run_kmeans_mod(cfg)


@hydra.main(config_path="../../configs/kmeans")  # path relative to this file
def main(cfg: DictConfig):  # pragma: no cover - thin wrapper
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    run_kmeans(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
