from __future__ import annotations
import hydra
from omegaconf import DictConfig

from quantization.vqvae.trainer.trainer import train_vqvae

# --- added suppression utilities ---
import logging, warnings

def _suppress_external_logs():
    targets = [
        "speechbrain",
        "speechbrain.utils.fetching",
        "speechbrain.utils.checkpoints",
        "speechbrain.utils.parameter_transfer",
        "speechbrain.dataio.encoder",
        "speechbrain.dataio",
    ]
    for name in targets:
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        lg.propagate = False
        for h in list(lg.handlers):
            h.setLevel(logging.ERROR)
    # Filter specific FutureWarnings from torch AMP / speechbrain
    warnings.filterwarnings(
        "ignore",
        message=r"`torch\.cuda\.amp\.custom_fwd",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"`torch\.cuda\.amp\.autocast",
        category=FutureWarning,
    )

@hydra.main(config_path="../configs", config_name="vqvae")
def main(cfg: DictConfig):
    _suppress_external_logs()
    train_vqvae(cfg)


if __name__ == "__main__":
    main()
