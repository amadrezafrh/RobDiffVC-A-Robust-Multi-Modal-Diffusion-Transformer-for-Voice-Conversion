"""Modular KMeans package.

Provides:
- data: file scanning & frame iteration utilities
- sampling: reservoir & estimation utilities
- trainer: Streaming / batch MiniBatchKMeans trainer
- logging_utils: aligned progress & validation logging helpers

Usage example:
    from quantization.kmeans.modules import KMeansTrainer
    trainer = KMeansTrainer(cfg)
    trainer.run()
"""
from .trainer import KMeansTrainer, run_kmeans
__all__ = ["KMeansTrainer", "run_kmeans"]
