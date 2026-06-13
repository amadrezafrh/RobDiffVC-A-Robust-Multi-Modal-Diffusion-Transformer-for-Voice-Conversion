"""
Hydra entry point for semantic feature generation.

This is a thin wrapper delegating to ``common.features.generate`` which
implements multiprocessing, registry loading, and dumping logic.
"""

from __future__ import annotations
import hydra
from omegaconf import DictConfig
from common.features.generate import run_feature_generation


# Specify version_base to silence Hydra compatibility warning.
@hydra.main(config_path="../configs")
def main(cfg: DictConfig):  # pragma: no cover - CLI wrapper
    # group_override = 'semantic' so the generic runner looks at cfg.semantic
    run_feature_generation(cfg, group_override="semantic")


if __name__ == "__main__":  # pragma: no cover
    main()
