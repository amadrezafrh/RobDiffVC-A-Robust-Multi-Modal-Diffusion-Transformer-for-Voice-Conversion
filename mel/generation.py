"""CLI interface for mel-spectrogram extraction (Hydra entry)."""
import hydra
from omegaconf import DictConfig
from common.features.generate import run_feature_generation


@hydra.main(config_path="../configs")
def main(cfg: DictConfig) -> None:
    run_feature_generation(cfg, group_override="mel")


if __name__ == "__main__":  # pragma: no cover
    main()
