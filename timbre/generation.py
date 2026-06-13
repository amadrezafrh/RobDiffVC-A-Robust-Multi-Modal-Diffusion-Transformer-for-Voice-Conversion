"""
Hydra entry point for timbre (ECAPA) feature generation.

Thin wrapper over common.features.generate which handles multiprocessing
and registry loading. Mirrors mel/semantic.
"""
from __future__ import annotations

# Suppress noisy logs/warnings only for this entrypoint
import logging
import warnings

# Ignore all FutureWarnings (e.g., torch.cuda.amp deprecation notices)
warnings.filterwarnings("ignore", category=FutureWarning)

# Silence DEBUG logs from the speechbrain library while keeping INFO+
logging.getLogger("speechbrain").setLevel(logging.INFO)

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs")
def main(cfg: DictConfig):  # pragma: no cover - CLI wrapper
    # Re-apply levels after Hydra potentially reconfigures logging
    logging.getLogger("speechbrain").setLevel(logging.INFO)

    # Import after applying filters to avoid import-time DEBUG logs
    from common.features.generate import run_feature_generation

    run_feature_generation(cfg, group_override="timbre")


if __name__ == "__main__":  # pragma: no cover
    main()
