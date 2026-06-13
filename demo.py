#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torchaudio
from omegaconf import OmegaConf

from common.audio import load_audio
from inference.utils import build_feature_extractors, load_acoustic_model, build_vocoder
from inference.sampler import SampleOptions, sample


def run(command: List[str], check: bool = True) -> subprocess.CompletedProcess:
    print("[CMD]", " ".join(command))
    return subprocess.run(command, check=check)


def run_capture(command: List[str]) -> str:
    print("[CMD]", " ".join(command))
    return subprocess.check_output(command, text=True)


def ffprobe_duration(path: Path) -> float:
    """Return duration in seconds using ffprobe."""
    out = run_capture([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ])
    data = json.loads(out)
    dur = float(data["format"]["duration"]) if "format" in data and "duration" in data["format"] else 0.0
    if dur <= 0:
        raise RuntimeError(f"Could not determine duration for {path}")
    return dur


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def list_prompts(prompts_dir: Path) -> List[Path]:
    valid_ext = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".wma", ".aac"}
    files = [p for p in prompts_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_ext]
    files.sort()
    if not files:
        raise FileNotFoundError(f"No prompt files found in {prompts_dir}")
    return files


def extract_audio_chunk_from_video(video: Path, start_sec: float, dur_sec: float, out_wav: Path, ar: int = 24000) -> None:
    # Use input seeking for speed; force mono to match inference expectations
    run([
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.6f}",
        "-t", f"{dur_sec:.6f}",
        "-i", str(video),
        "-vn",
        "-ac", "1",
        "-ar", str(ar),
        str(out_wav),
    ])


def concat_wavs(wavs: List[Path], out_wav: Path) -> None:
    concat_file = out_wav.parent / "concat_list.txt"
    with concat_file.open("w") as f:
        for w in wavs:
            f.write(f"file '{w.as_posix()}'\n")
    run([
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(out_wav),
    ])


def mux_audio_with_video(video: Path, audio: Path, out_video: Path) -> None:
    # Map video from original (no re-encode), audio from converted chunks
    run([
        "ffmpeg", "-y",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(out_video),
    ])


def device_from_cfg(cfg) -> torch.device:
    dev = getattr(cfg.inference, 'device', 'cuda' if torch.cuda.is_available() else 'cpu')
    if isinstance(dev, str) and dev.startswith('cuda') and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(dev)


def compute_features_for_pair(
    cfg,
    device: torch.device,
    sem_extractor,
    mel_extractor,
    timbre_extractor,
    source_path: Path,
    prompt_path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    # Load raw audio as mono tensors at required sample rates
    # Semantic expects 16k always in given configs
    src16, _ = load_audio(str(source_path), target_sr=cfg.semantic.sample_rate, mono=True)
    pr16, _ = load_audio(str(prompt_path), target_sr=cfg.semantic.sample_rate, mono=True)

    # Optional cap to avoid OOM with extremely long prompts (mirrors utils.extract_all_features)
    max_sec = int(getattr(cfg.inference, 'max_source_seconds', 0))
    if max_sec and max_sec > 0:
        max_samples_16 = max_sec * cfg.semantic.sample_rate
        pr16 = pr16[..., :max_samples_16]

    src16 = src16.to(device).squeeze(0)
    pr16 = pr16.to(device).squeeze(0)

    # Mel may be 16k (hifigan) or 24k (vocos)
    mel_sr = cfg.mel.sample_rate
    src_mel_wav, _ = load_audio(str(source_path), target_sr=mel_sr, mono=True)
    pr_mel_wav, _ = load_audio(str(prompt_path), target_sr=mel_sr, mono=True)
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

    return u_pr, u_src, m_pr, m_src, e_pr, e_src


def process_chunk_inproc(
    cfg,
    device: torch.device,
    acoustic_model,
    vocoder,
    sem_extractor,
    mel_extractor,
    timbre_extractor,
    chunk_wav: Path,
    prompt_wav: Path,
    n_mels: int,
    out_wav_path: Path,
) -> None:
    # Compute features
    u_pr, u_src, m_pr, m_src, e_pr, e_src = compute_features_for_pair(
        cfg, device, sem_extractor, mel_extractor, timbre_extractor, chunk_wav, prompt_wav
    )

    # Build sampling options
    uncond_paths = None
    try:
        up = getattr(cfg.inference, 'unconditional_paths', None)
        if up is not None:
            uncond_paths = [dict(p) for p in up]
    except Exception:
        uncond_paths = None

    opts = SampleOptions(
        steps=int(cfg.inference.steps),
        cfg_strength=float(cfg.inference.cfg_strength),
        solver=str(cfg.inference.solver),
        sway_sampling=None if cfg.inference.sway_sampling is None else float(cfg.inference.sway_sampling),
        use_epss=bool(cfg.inference.use_epss),
        unconditional_paths=uncond_paths,
    )

    # Sample mels
    mel_out = sample(
        acoustic_model=acoustic_model,
        units_prompt=u_pr,
        units_source=u_src,
        mel_prompt=m_pr,
        mel_source=m_src,
        ecapa_prompt=e_pr,
        ecapa_source=e_src,
        device=device,
        n_mels=n_mels,
        opts=opts,
    )

    # Decode only the source portion to match the chunk duration
    T_p = m_pr.size(0)
    mel_source_only = mel_out[T_p:].T
    wav_src = vocoder.generate(mel_source_only)

    torchaudio.save(str(out_wav_path), wav_src.unsqueeze(0).cpu(), vocoder.sample_rate)



def main():
    parser = argparse.ArgumentParser(description="Demo: multi-speaker voice conversion on a demo video")
    parser.add_argument("--video", type=str, default=str(Path("demo") / "cropped_video.mp4"), help="Input demo video path")
    parser.add_argument("--prompts", type=str, default=str(Path("demo") / "prompts"), help="Directory containing prompt audio files")
    parser.add_argument("--config-name", type=str, default="base_v1_soft_hifi_16khz", help="Hydra config name for inference")
    parser.add_argument("--tmp", type=str, default=str(Path("demo") / "tmps"), help="Temporary working directory for chunks and outputs")
    parser.add_argument("--out", type=str, default=str(Path("demo") / "demo.mp4"), help="Final output video path")
    parser.add_argument("--sr", type=int, default=24000, help="Intermediate chunk audio sample rate")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    prompts_dir = Path(args.prompts).resolve()
    tmp_dir = Path(args.tmp).resolve()
    out_video = Path(args.out).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    ensure_dir(prompts_dir)
    ensure_dir(tmp_dir)
    ensure_dir(out_video.parent)

    # Load config
    config_path = Path(__file__).resolve().parent / "configs" / f"{args.config_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    cfg = OmegaConf.load(str(config_path))

    # Device and models
    device = device_from_cfg(cfg)
    acoustic = load_acoustic_model(cfg, device)
    sem_extractor, mel_extractor, timbre_extractor = build_feature_extractors(cfg, device)
    voc = build_vocoder(cfg, device)
    n_mels = int(cfg.mel.n_mels)

    prompts = list_prompts(prompts_dir)
    print(f"Found {len(prompts)} prompt(s) in {prompts_dir}")

    duration = ffprobe_duration(video_path)
    print(f"Video duration: {duration:.3f}s")
    num_chunks = len(prompts)
    chunk_dur = duration / num_chunks

    converted_chunks: List[Path] = []

    for idx, prompt in enumerate(prompts):
        start = idx * chunk_dur
        # Ensure the last chunk goes to the end to avoid rounding gaps
        dur = duration - start if idx == num_chunks - 1 else chunk_dur

        src_chunk = tmp_dir / f"chunk_{idx:03d}_src.wav"
        extract_audio_chunk_from_video(video_path, start, dur, src_chunk, ar=args.sr)

        final_named = tmp_dir / f"converted_{idx:03d}.wav"
        process_chunk_inproc(
            cfg=cfg,
            device=device,
            acoustic_model=acoustic,
            vocoder=voc,
            sem_extractor=sem_extractor,
            mel_extractor=mel_extractor,
            timbre_extractor=timbre_extractor,
            chunk_wav=src_chunk,
            prompt_wav=prompt,
            n_mels=n_mels,
            out_wav_path=final_named,
        )

        converted_chunks.append(final_named)
        print(f"Converted chunk {idx+1}/{num_chunks}: {final_named}")

    concat_audio = tmp_dir / "converted_full.wav"
    concat_wavs(converted_chunks, concat_audio)

    mux_audio_with_video(video_path, concat_audio, out_video)
    print(f"Done. Wrote: {out_video}")


if __name__ == "__main__":
    main() 