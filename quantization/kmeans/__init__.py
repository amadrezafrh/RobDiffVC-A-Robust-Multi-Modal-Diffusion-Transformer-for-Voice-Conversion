"""KMeans quantization package.

Public API:
    - KMeansTrainer: streaming/batch MiniBatchKMeans trainer
    - run_kmeans(cfg): CLI-friendly entry point

Implementation lives in `quantization.kmeans.modules`.
"""
from .modules.trainer import KMeansTrainer, run_kmeans  # re-export

__all__ = ["KMeansTrainer", "run_kmeans"]
