# RobDiffVC: A Robust Multi-Modal Diffusion Transformer for Voice Conversion

Diffusion-transformer voice conversion. Successor to RobVC: replaces the
autoregressive cross-attention mel decoder with a flow-matching DiT that
denoises a mel-spectrogram in parallel, conditioned on three frozen
upstream signals (HuBERT semantic units, ECAPA frame-level timbre, a
masked clean mel context). All components are public and openly
licensed, so the full pipeline runs end-to-end on LibriTTS / VCTK
without any closed dependency.

<p align="center"><img src="demo/Design.drawio.png" width="720"/></p>
<p align="center"><em>Top-level architecture: frozen extractors feed the DiT, which produces a mel for a frozen HiFi-GAN-class vocoder.</em></p>

## Table of Contents

1. [Overview](#overview)
2. [Setup Guide](#setup-guide)
3. [Quickstart](#quickstart)
4. [Architecture](#architecture)
5. [Configuration](#configuration)
6. [Training](#training)
7. [Inference](#inference)
8. [RL Fine-Tuning of the CFG Schedule](#rl-fine-tuning-of-the-cfg-schedule)
9. [Repository Layout](#repository-layout)
10. [Disclaimers and Attribution](#disclaimers-and-attribution)

## Overview

Voice conversion takes a short prompt audio from a target speaker and a
source utterance from anyone else, and outputs the source utterance
spoken in the target voice. RobDiffVC reframes the acoustic model as a
**conditional flow-matching DiT**: a 16-layer diffusion transformer that
predicts the velocity field of a rectified-flow ODE from `t = 0`
(Gaussian noise) to `t = 1` (clean mel), conditioned on three frozen
extractor outputs.

Key design choices:

- **Flow matching, not DDPM.** The training target is
  `u_t = x_1 - x_0` with linear interpolant
  `x_t = (1 - t) x_0 + t x_1`. Constant-norm target, no noise-level
  weighting, well-behaved with large-step ODE solvers (Euler / midpoint
  / RK4).
- **F5-TTS style self-supervised masking.** A single training utterance
  is used as both prompt and target; a random 40&ndash;70&nbsp;% span is
  masked and the model is asked to in-paint it. Same checkpoint covers
  voice conversion and reconstruction at inference.
- **Multi-modal classifier-free guidance.** The three conditioning
  streams (semantic units, ECAPA timbre, masked mel) are dropped with
  independent Bernoulli probabilities at train time. At inference,
  CFG is generalised over `K` unconditional paths and combined as
  `(1 + &Sigma; &alpha;) v_c - &Sigma; &alpha; v_u^(k)`.
- **Module registry.** Each feature stage is a separate package with
  its own registry; swapping a HuBERT variant or a vocoder is a config
  edit, not a code change.
- **Optional RL fine-tuning** of the per-step CFG schedule against a
  speaker-similarity reward (frozen DiT, PPO on a small MLP policy).

## Setup Guide

### Prerequisites

- Python 3.10 or later
- PyTorch 2.4 or later with CUDA 11.8 or later
- ~24&nbsp;GB GPU memory for training the default 16-layer DiT (smaller for inference)
- ~50&nbsp;GB free disk for LibriTTS train-clean-100 + train-clean-360 plus the precomputed feature cache

### Step 1: Clone and create a virtual environment

```bash
git clone https://github.com/amadrezafrh/RobDiffVC-A-Robust-Multi-Modal-Diffusion-Transformer-for-Voice-Conversion.git robdiffvc
cd robdiffvc
python -m venv .venv && source .venv/bin/activate
```

### Step 2: Install dependencies

```bash
# Core
pip install torch torchaudio omegaconf hydra-core

# Feature extractors
pip install fairseq speechbrain rotary-embedding-torch

# Numerics + logging
pip install numpy pandas scikit-learn tensorboard joblib

# Optional: RL fine-tuning stage
pip install gymnasium stable-baselines3
```

fairseq pins a few transitive packages; `semantic/extractor.py` ships the
patches needed to make it coexist with modern PyTorch (`weights_only=False`
default) and modern Hydra (`compose` signature change).

### Step 3: Download pretrained weights

Everything lives under a top-level `weights/` directory (git-ignored).

| File | Where it comes from |
| ---- | ------------------- |
| `weights/hubert_base_ls960.pt` | [fairseq HuBERT-base](https://github.com/facebookresearch/fairseq/blob/main/examples/hubert/README.md). |
| `weights/km100.bin` | Either train your own with `python -m quantization.kmeans.train --config-name kmeans128`, or drop in a precomputed `.bin` / `.npy` file. |
| `weights/vocoder/` | A HiFi-GAN or Vocos checkpoint matching the mel config (`24 kHz`, `n_fft = 1024`, `hop = 256`, `n_mels = 100`). |
| `weights/ecapa/` | Auto-downloaded by speechbrain on first use; no manual step. |

### Step 4: Prepare the dataset

Download [LibriTTS](https://www.openslr.org/60/) (train-clean-100 +
train-clean-360 + dev-clean) and extract under `dataset/libritts/`. The
expected layout:

```
dataset/libritts/wavs/
|- train-clean-100/<speaker>/<book>/*.wav
|- train-clean-360/<speaker>/<book>/*.wav
`- dev-clean/<speaker>/<book>/*.wav
```

### Step 5: Precompute features

```bash
python -m preprocess.generation --config-name base_v1_hubert
```

This runs the three frozen extractors once and writes per-modality `.npy`
files under `dataset/libritts-split/{mels,discrete100,ecapa}/{train,dev}/`.
The acoustic trainer then reads from this directory via memory mapping.

### Step 6: Train, sample, and (optionally) fine-tune

See [Quickstart](#quickstart) and the deeper [Training](#training),
[Inference](#inference), and [RL Fine-Tuning](#rl-fine-tuning-of-the-cfg-schedule)
sections below.

## Quickstart

Three stages, all driven by Hydra configs under `configs/`:

```bash
# 1. Precompute mel, units, and ECAPA features for the dataset
python -m preprocess.generation --config-name base_v1_hubert

# 2. Train the acoustic DiT (writes checkpoints under checkpoints/acoustic-v5-<ds>/)
python -m acoustic.train --config-name base_v1_hubert

# 3. Run inference on a (prompt, source) pair
python -m inference.main --config-name base_v1_hubert \
    inference.prompt=examples/prompt.wav \
    inference.source=examples/source.wav \
    inference.out=outputs/converted.wav
```

A converted waveform lands at `outputs/converted.wav` at the configured
sample rate (24&nbsp;kHz with the default vocos-style mel target).

## Architecture

Five blocks in sequence; only the acoustic stage trains.

| Stage | What it produces | Frozen? | Source |
| ----- | ---------------- | ------- | ------ |
| `semantic/` | HuBERT layer-9 + k-means(100) integer tokens at 50&nbsp;Hz | yes | `semantic/extractor.py` |
| `timbre/`   | ECAPA `asp.tdnn` frame embeddings, 128-d at ~100&nbsp;Hz | yes | `timbre/extractor.py` |
| `mel/`      | Vocos-style log-mel target, `n_mels = 100` at 24&nbsp;kHz | yes | `mel/extractor.py` |
| `acoustic/` | 16-layer DiT predicting flow-matching velocity | **trains** | `acoustic/model.py` |
| `vocoder/`  | HiFi-GAN / Vocos waveform synthesis | yes | `vocoder/factory.py` |

The DiT itself stacks `DiTBlock` 16&times; with `d_model = 768`,
`d_ff = 3072`, 16 heads, RoPE + QK-RMSNorm attention, AdaLN time
modulation with zero-init linears, and a Mish-activated
`ConvPositionEmbedding` after the input projection. The input embedding
concatenates `[x_t, masked_mel, units_aligned, ecapa_aligned,
presence_flags]` for a total `d_input = 2*mel_dim + units_dim + ecapa_dim + 3 = 587`
before the projection to `d_model`.

The complete walk-through (math, layer-by-layer derivation, training
objective, sampler) lives at
[amadrezafrh.github.io/projects/robdiffvc.html](https://amadrezafrh.github.io/projects/robdiffvc.html).

## Configuration

All knobs live in one YAML per training run under `configs/`. The
default `base_v1_hubert.yaml` is the public reference:

```yaml
model_params:
  unified_dim: 256
  content_embedding_type: disc
  n_clusters: 100
  use_ecapa: true
  ecapa_dim: 128

  # Independent CFG dropout per modality
  audio_drop_prob: 0.20
  units_drop_prob: 0.15
  ecapa_drop_prob: 0.20

  diffusion_transformer:
    mel_dim: 100
    d_input: 584          # 2*mel + units + ecapa (+3 presence flags added inside)
    d_model: 768
    d_ff:    3072
    layers:  16
    heads:   16
    qk_norm: true

train_params:
  n_epochs: 10
  learning_rate: 4.5e-5
  batch_size: 2
  grad_accum_steps: 8
  ema_decay: 0.999
  frac_lengths_mask: [0.4, 0.7]  # F5-TTS style masking
```

Three preset configs ship with the repo:

| Config | Purpose |
| ------ | ------- |
| `base_v1_hubert.yaml` | Discrete HuBERT units (k-means 100) + Vocos mel @ 24&nbsp;kHz. Default. |
| `base_v1_discrete_vocos_24khz.yaml` | Same as above with explicit Vocos vocoder selection. |
| `base_v1_soft_hifi_16khz.yaml` | Soft (continuous) HuBERT units + HiFi-GAN @ 16&nbsp;kHz. |
| `rl.yaml` | RL fine-tuning config (see Section 8). |

## Training

`acoustic/trainer/trainer.py` handles:

- AdamW (`lr = 4.5e-5`, `wd = 0.01`, `betas = (0.9, 0.999)`).
- `SequentialLR(LinearLR warm-up, LinearLR decay)` over `n_epochs` &times;
  `len(loader) / grad_accum_steps`.
- Gradient accumulation 8&times;, clipping at `&Vert;&middot;&Vert; = 1.0`.
- Parameter EMA at `decay = 0.999`; inference loads EMA weights only.
- Mixed precision via `torch.autocast(fp16)`, no `GradScaler` (zero-init
  + QK-RMSNorm keep gradients well-behaved).
- Dynamic batch sampler (`DynamicBatchSampler`) packs utterances up to
  `frames_threshold` mel frames so per-step memory stays flat across the
  uneven utterance-length distribution.

Run:

```bash
python -m acoustic.train --config-name base_v1_hubert
```

TensorBoard logs land under `checkpoints/<subdir>/logs/`; the resolved
config is dumped alongside the checkpoint for reproducibility.

## Inference

`inference/sampler.py` integrates the velocity field with a configurable
explicit solver. Three knobs control cost vs. quality:

- **Step count** `N &isin; {16, 32, 64}`. Default 32 Euler is &asymp;2&times;
  real time on an RTX 4090 for a 5&nbsp;s utterance.
- **Time grid.** Uniform by default; an `EPSS` table (F5-TTS / Matcha-TTS)
  concentrates samples near `t = 0` where the velocity is steepest, and
  an optional `sway_sampling` reshape bends the grid further.
- **Solver.** `euler` | `midpoint` | `rk4`. Midpoint at `N = 32` matches
  RK4 at `N = 16`; Euler at `N = 32` is within ~2&nbsp;% on speaker
  similarity in our evaluation.

Generalised multi-path CFG is computed inside one batched forward pass
per ODE step: a conditional pass and `K` unconditional passes (each with
a different drop pattern) are stacked into one tensor and mixed on the
GPU as `(1 + &Sigma; &alpha;) v_c - &Sigma; &alpha; v_u^(k)` with the
per-step strength row.

```bash
python -m inference.main --config-name base_v1_hubert \
    inference.prompt=examples/prompt.wav \
    inference.source=examples/source.wav \
    inference.steps=32 \
    inference.solver=euler \
    inference.out=outputs/converted.wav
```

## RL Fine-Tuning of the CFG Schedule

Holding the multi-path strengths `&alpha;^(k)` flat across the ODE
trajectory leaves quality on the table. `policy/` defines an MDP where
each ODE step is an action: a `MultiDiscrete` over bins picks the
strength row, the state is a low-dimensional velocity-summary vector,
and the terminal reward is a weighted combination of ECAPA speaker
similarity (vs. prompt and vs. source), ASR WER vs. source, and an F0
error.

| Piece | Source |
| ----- | ------ |
| Stateful one-step sampler | `policy/interactive_sampler.py` |
| Gymnasium env             | `policy/env.py` |
| Reward metrics            | `policy/metrics.py` |
| PPO trainer (SB3)         | `policy/train.py` |
| Full derivation           | `policy/RL_Formulation.md` |

Run:

```bash
python -m policy.train --config-name rl
```

The trained policy is exported as an `(N &times; K)` schedule table that
the production sampler ingests via `cfg_strength_schedule`. End users
pick *flat* or *rl-tuned* through a config flag.

## Repository Layout

```
.
|- semantic/         HuBERT / soft / discrete extractors + registry
|- timbre/           ECAPA-TDNN frame-level embedding (asp.tdnn hook)
|- mel/              Log-mel target (vocos-style)
|- acoustic/         DiT, multi-modal embedding, training loop
|  |- model.py       AcousticModel + DiffusionTransformer
|  |- modules/       DiTBlock, AdaLayerNorm, attention, upsampling, embeddings
|  |- data.py        SingleAudioDataset, DynamicBatchSampler, flow-matching inputs
|  |- trainer/       train_acoustic + checkpointing + EMA
|  `- train.py       Hydra entry point
|- vocoder/          Registry-based vocoder factory (HiFi-GAN / Vocos / ...)
|- quantization/     k-means and VQ-VAE training for the content codebook
|- preprocess/       Generic feature-dump pipeline driven by configs
|- inference/        Sampler (Euler / midpoint / RK4), multi-path CFG, CLI
|- policy/           RL fine-tuning of the per-step CFG schedule
|- common/           Audio I/O, feature registry, file helpers
|- configs/          Hydra configs (default: base_v1_hubert.yaml)
|- demo/             System diagram + demo video
`- README.md
```

## Disclaimers and Attribution

RobDiffVC is a lab-external reimplementation of my master thesis project
[RobVC](https://amadrezafrh.github.io/projects/robvc.html) developed at
the TU Darmstadt CROSSING lab. The thesis code itself cannot be released
publicly; RobDiffVC re-derives the architecture from open components
only, replaces the autoregressive cross-attention acoustic block with a
flow-matching DiT, and gains a smaller, faster, parallel-sampling model
in the process.

All code in this repository (the diffusion transformer, the input
embedding and CFG dropout machinery, the F5-TTS style data pipeline,
the flow-matching trainer, the multi-path CFG sampler, the RL policy,
and the registry-based feature/vocoder factories) is original work. The
upstream dependencies are used as-is under their respective licences:

- [fairseq](https://github.com/facebookresearch/fairseq) HuBERT
  checkpoint for the semantic stream.
- [speechbrain](https://github.com/speechbrain/speechbrain) ECAPA-TDNN
  for the timbre stream.
- [F5-TTS](https://github.com/SWivid/F5-TTS) and
  [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) for the
  flow-matching formulation, the EPSS step schedule, and the random
  masking objective.
- A HiFi-GAN / Vocos-class vocoder for waveform synthesis.

Training datasets are
[LibriTTS](https://www.openslr.org/60/) (train-clean-100 +
train-clean-360) and optionally
[VCTK](https://datashare.ed.ac.uk/handle/10283/3443); no proprietary
data is used.
