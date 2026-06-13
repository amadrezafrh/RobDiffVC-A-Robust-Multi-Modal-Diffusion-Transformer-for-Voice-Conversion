from __future__ import annotations
import sys
from pathlib import Path
import torch
import torchaudio
from omegaconf import DictConfig, OmegaConf
import hydra
import logging
import warnings

from inference.utils import extract_all_features, load_acoustic_model, build_vocoder
from inference.sampler import sample, SampleOptions


def _silence_logs():
    # Reduce verbosity from external libs
    for name, level in [
        ("speechbrain", logging.ERROR),
        ("speechbrain.utils.fetching", logging.ERROR),
        ("speechbrain.utils.checkpoints", logging.ERROR),
        ("speechbrain.utils.parameter_transfer", logging.ERROR),
        ("speechbrain.dataio.encoder", logging.ERROR),
        ("fairseq", logging.WARNING),
    ]:
        try:
            logging.getLogger(name).setLevel(level)
        except Exception:
            pass
    # Suppress common deprecation/user warnings shown in logs provided
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"speechbrain\.utils\.autocast")
    warnings.filterwarnings("ignore", category=UserWarning, message=r".*hydra\.experimental\.initialize\(\) is no longer experimental.*")
    warnings.filterwarnings("ignore", category=UserWarning, message=r".*Usage of deprecated keyword in package header.*")
    warnings.filterwarnings("ignore", category=UserWarning, message=r".*automatic_schema_matching.*")


def _device_from_cfg(cfg: DictConfig) -> torch.device:
    dev = getattr(cfg.inference, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
    if dev.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(dev)


def run(cfg: DictConfig) -> None:
    _silence_logs()
    device = _device_from_cfg(cfg)

    src = Path(cfg.inference.source)
    pr = Path(cfg.inference.prompt)
    if not src.exists():
        raise FileNotFoundError(f"source not found: {src}")
    if not pr.exists():
        raise FileNotFoundError(f"prompt not found: {pr}")

    # Load acoustic model
    acoustic = load_acoustic_model(cfg, device)

    # Extract features (semantic units, mel, ecapa)
    io = extract_all_features(cfg, device, str(src), str(pr))

    # Choose vocoder
    voc = build_vocoder(cfg, device)
    n_mels = int(cfg.mel.n_mels)

    # Diagnostics for potential OOM
    T_p, T_s = int(io.mel_prompt.size(0)), int(io.mel_source.size(0))
    T_total = T_p + T_s
    print(f"[Inference] Frames: prompt={T_p}, source={T_s}, total={T_total}, n_mels={n_mels}")

    # Resolve unconditional paths from cfg if provided
    uncond_paths = None
    try:
        if hasattr(cfg.inference, 'unconditional_paths'):
            up = cfg.inference.unconditional_paths
            # Normalize to list of dicts
            if up is not None:
                uncond_paths = [dict(p) for p in up]
    except Exception:
        pass

    opts = SampleOptions(
        steps=int(cfg.inference.steps),
        cfg_strength=float(cfg.inference.cfg_strength),
        solver=str(cfg.inference.solver),
        sway_sampling=None if cfg.inference.sway_sampling is None else float(cfg.inference.sway_sampling),
        use_epss=bool(cfg.inference.use_epss),
        unconditional_paths=uncond_paths,
    )

    mel_out = sample(
        acoustic_model=acoustic,
        units_prompt=io.units_prompt,
        units_source=io.units_source,
        mel_prompt=io.mel_prompt,
        mel_source=io.mel_source,
        ecapa_prompt=io.ecapa_prompt,
        ecapa_source=io.ecapa_source,
        device=device,
        n_mels=n_mels,
        opts=opts,
    )  # (T, n_mels)

    # Decode
    wav_full = voc.generate(mel_out.T)

    # Optional parts
    T_p = io.mel_prompt.size(0)
    save_parts = bool(getattr(cfg.inference, 'save_parts', True))

    out_prefix = Path(cfg.inference.output_prefix)
    out_sr = voc.sample_rate
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    torchaudio.save(str(out_prefix) + "_full.wav", wav_full.unsqueeze(0), out_sr)

    if save_parts:
        mel_prompt_only = mel_out[:T_p].T
        mel_source_only = mel_out[T_p:].T
        wav_pr = voc.generate(mel_prompt_only)
        wav_src = voc.generate(mel_source_only)
        torchaudio.save(str(out_prefix) + "_prompt.wav", wav_pr.unsqueeze(0), out_sr)
        torchaudio.save(str(out_prefix) + "_source.wav", wav_src.unsqueeze(0), out_sr)

    print(f"Saved outputs at {out_sr} Hz with prefix: {out_prefix}")


@hydra.main(config_path="../configs")
def main(cfg: DictConfig):
    run(cfg)


if __name__ == "__main__":
    main()
