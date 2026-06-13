"""
Hydra entry point for dataset preprocessing.

Run similar to semantic/generation.py, e.g.:
  python -m preprocess.generation --config-name base_v1_soft_hifi_16khz \
      dataset.raw_dir=dataset/libritts dataset.processed_dir=dataset/libritts-split
"""

from __future__ import annotations
from pathlib import Path
import hydra
from omegaconf import DictConfig
import logging

# Trigger registration side-effects
from . import datasets as _datasets  # noqa: F401
from .datasets.registry import get_preprocessor_class

logger = logging.getLogger(__name__)


def create_preprocessor(cfg: DictConfig):
    name = str(cfg.dataset.name).lower()
    cls = get_preprocessor_class(name)
    if cls is None:
        # fallback to custom if unknown
        cls = get_preprocessor_class("custom")
    if cls is None:
        raise ValueError(f"Unknown dataset preprocessor: {name}")
    return cls(cfg)


@hydra.main(config_path="../configs")
def main(cfg: DictConfig):  # pragma: no cover - CLI wrapper
    raw_dir = Path(cfg.dataset.raw_dir)
    processed_dir = Path(cfg.dataset.processed_dir)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    pre = create_preprocessor(cfg)

    logger.info(f"[Preprocess] dataset={cfg.dataset.name}")
    logger.info(
        f"Durations: [{cfg.dataset.min_length}, {cfg.dataset.max_length}] sec @ {cfg.dataset.sample_rate} Hz"
    )
    logger.info(f"Input directory:  {raw_dir}")
    logger.info(f"Output directory: {processed_dir}")

    pre.preprocess_dataset(raw_dir, processed_dir)
    logger.info("Dataset preprocessing complete!")


if __name__ == "__main__":  # pragma: no cover
    main()
