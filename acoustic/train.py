from __future__ import annotations
import os
import logging
import hydra
from omegaconf import DictConfig

from .trainer.trainer import train_acoustic

# Point Hydra to project-level configs directory; default config is provided via CLI
@hydra.main(config_path="../configs", config_name=None)
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s][%(name)s][%(levelname)s] - %(message)s')
    # train_acoustic now auto-detects fine_tune_acoustic.enabled
    train_acoustic(cfg)

if __name__ == "__main__":
    main()
