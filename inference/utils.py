from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import torch
import torchaudio

from omegaconf import DictConfig

from common.audio import load_audio
from semantic.extractor import SoftHuBERTExtractor, KMeansQuantizedHuBERTExtractor, DiscreteHuBERTExtractor
from mel.extractor import MelSpectrogramExtractor
from timbre.extractor import ECAPATimbreExtractor, ECAPAKMeansTimbreExtractor

from vocoder.factory import create_vocoder
from acoustic.model import AcousticModel

@dataclass
class InferenceIO:
    units_prompt: torch.Tensor
    units_source: torch.Tensor
    mel_prompt: torch.Tensor      # (T_p, n_mels)
    mel_source: torch.Tensor      # (T_s, n_mels)
    ecapa_prompt: Optional[torch.Tensor]  # (T_p, C) or token ids (T_p,)
    ecapa_source: Optional[torch.Tensor]  # (T_s, C) or token ids (T_s,)


def _resolve_weights_dir() -> Path:
    import os
    return Path(os.environ.get("HYDRA_ORIGINAL_CWD", str(Path.cwd())))


def load_acoustic_model(cfg: DictConfig, device: torch.device, checkpoint_override: Optional[str] = None) -> AcousticModel:
    model = AcousticModel(cfg.model_params).to(device)
    ckpt_path = Path(checkpoint_override or cfg.inference.acoustic_checkpoint)
    if ckpt_path.is_dir():
        # pick the latest *.pt file
        cand = sorted(ckpt_path.glob("*.pt"))
        if not cand:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_path}")
        ckpt_path = cand[-1]
    ckpt = torch.load(ckpt_path, map_location=device)
    from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
    # Prefer EMA when available
    state = ckpt.get("ema")
    if isinstance(state, dict):
        consume_prefix_in_state_dict_if_present(state, "module.")
        model.load_state_dict(state, strict=False)
    else:
        # older format: list of tensors
        for p, s in zip(model.parameters(), state):
            p.data.copy_(s.to(device))
    model.eval()
    return model


def build_feature_extractors(cfg: DictConfig, device: torch.device):
    # Semantic units
    sem_cfg = cfg.semantic
    sem_impl = str(sem_cfg.type)
    # allow overrides from inference.semantic_overrides, but only apply non-null keys
    over = getattr(cfg, "inference", {}).get("semantic_overrides", {}) if hasattr(cfg, "inference") else {}
    try:
        from omegaconf import OmegaConf
        if over:
            if hasattr(over, 'items'):
                filtered = {k: v for k, v in over.items() if v is not None}
            else:
                filtered = {}
            if filtered:
                sem_cfg = OmegaConf.merge(sem_cfg, OmegaConf.create(filtered))
    except Exception:
        pass

    if sem_impl == "continuous":
        sem_extractor = SoftHuBERTExtractor(sem_cfg).to(device)
    elif sem_impl == "discrete":
        sem_extractor = DiscreteHuBERTExtractor(sem_cfg).to(device)
    elif sem_impl == "kmeans":
        sem_extractor = KMeansQuantizedHuBERTExtractor(sem_cfg).to(device)
    else:
        raise ValueError(f"Unsupported semantic extractor type: {sem_impl}")

    # Mel extractor
    mel_extractor = MelSpectrogramExtractor(cfg.mel).to(device)

    # ECAPA timbre (optional)
    timbre_extractor = None
    if getattr(cfg.model_params, 'use_ecapa', False):
        timbre_cfg = cfg.timbre
        if timbre_cfg.type == 'ecapa_kmeans':
            timbre_extractor = ECAPAKMeansTimbreExtractor(timbre_cfg).to(device)
        elif timbre_cfg.type in ('ecapa_tdnn', 'ecapa'):
            timbre_extractor = ECAPATimbreExtractor(timbre_cfg).to(device)
        else:
            raise ValueError(f"Unsupported timbre extractor type: {timbre_cfg.type}")

    return sem_extractor, mel_extractor, timbre_extractor


def extract_all_features(cfg: DictConfig, device: torch.device, source_path: str, prompt_path: str) -> InferenceIO:
    sem_extractor, mel_extractor, timbre_extractor = build_feature_extractors(cfg, device)

    # Load raw audio as mono tensors at required sample rates
    # Semantic expects 16k always in given configs
    from common.audio import load_audio as _la
    src16, _ = _la(source_path, target_sr=cfg.semantic.sample_rate, mono=True)
    pr16, _ = _la(prompt_path, target_sr=cfg.semantic.sample_rate, mono=True)

    # Optional cap to avoid OOM with extremely long sources
    max_sec = int(getattr(cfg.inference, 'max_source_seconds', 0))
    if max_sec and max_sec > 0:
        max_samples_16 = max_sec * cfg.semantic.sample_rate
        pr16 = pr16[..., :max_samples_16]

    src16 = src16.to(device).squeeze(0)
    pr16 = pr16.to(device).squeeze(0)

    # Mel may be 16k (hifigan) or 24k (vocos)
    mel_sr = cfg.mel.sample_rate
    src_mel_wav, _ = _la(source_path, target_sr=mel_sr, mono=True)
    pr_mel_wav, _ = _la(prompt_path, target_sr=mel_sr, mono=True)
    if max_sec and max_sec > 0:
        max_samples_mel = max_sec * mel_sr
        pr_mel_wav = pr_mel_wav[..., :max_samples_mel]
    src_mel_wav = src_mel_wav.to(device).squeeze(0)
    pr_mel_wav = pr_mel_wav.to(device).squeeze(0)

    with torch.inference_mode():
        # Semantic units
        u_src = sem_extractor.compute(src16).cpu()
        u_pr = sem_extractor.compute(pr16).cpu()
        # Mel features
        m_src = mel_extractor.compute(src_mel_wav).transpose(0, 1).cpu()  # (T, C)
        m_pr = mel_extractor.compute(pr_mel_wav).transpose(0, 1).cpu()
        # ECAPA timbre (optional)
        if timbre_extractor is not None:
            e_src = timbre_extractor.compute(src16).cpu()
            e_pr = timbre_extractor.compute(pr16).cpu()
            if e_src.dim() == 3 and e_src.size(0) == 1:
                e_src = e_src.squeeze(0)
            if e_pr.dim() == 3 and e_pr.size(0) == 1:
                e_pr = e_pr.squeeze(0)
        else:
            e_src = None
            e_pr = None

    return InferenceIO(units_prompt=u_pr, units_source=u_src, mel_prompt=m_pr, mel_source=m_src, ecapa_prompt=e_pr, ecapa_source=e_src)


def build_vocoder(cfg: DictConfig, device: torch.device):
    return create_vocoder(cfg, device=str(device))
