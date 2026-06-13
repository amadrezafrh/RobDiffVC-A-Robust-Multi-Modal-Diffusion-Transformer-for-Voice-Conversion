# Configs

Every stage of the pipeline is driven by a Hydra / OmegaConf YAML
config under this directory. The trainer, the preprocess pipeline, the
inference CLI, and the RL stage all take a `--config-name` argument
that resolves to one of the files here.

## Preset configs

| File | Stage | Description |
| ---- | ----- | ----------- |
| `base_v1_hubert.yaml` | preprocess + train | **Default.** Discrete HuBERT-layer-9 + k-means(100) for content, ECAPA-TDNN for timbre, Vocos-style mel @ 24 kHz, 16-layer DiT. Used in the README quickstart. |
| `base_v1_discrete_vocos_24khz.yaml` | preprocess + train | Same content/timbre/mel as above, with the vocoder block pinned to a Vocos checkpoint explicitly. Useful if you maintain several vocoders side-by-side. |
| `base_v1_soft_hifi_16khz.yaml` | preprocess + train | Soft (continuous, 256-d) HuBERT units + HiFi-GAN @ 16 kHz. Trades modelling capacity for a lighter vocoder pipeline. |
| `rl.yaml` | RL fine-tuning | Defines the per-step CFG schedule MDP: unconditional paths, action bins, reward weights, total-strength cap. Loaded by `policy/train.py`. |
| `vqvae.yaml` | quantization | VQ-VAE training config for an alternative discrete codebook for content (instead of k-means). |
| `kmeans/kmeans{64,128,256,512,1024}.yaml` | quantization | K-means training configs at multiple codebook sizes. The codebook trained here becomes the `weights/km*.bin` consumed by the semantic extractor. |

## How configs are loaded

The training entry point is a Hydra app:

```python
# acoustic/train.py
@hydra.main(config_path="../configs", config_name=None)
def main(cfg: DictConfig):
    train_acoustic(cfg)
```

`--config-name <name>` (without the `.yaml` suffix) selects the file
inside `configs/`. CLI overrides follow the standard Hydra grammar:

```bash
python -m acoustic.train --config-name base_v1_hubert \
    train_params.batch_size=4 \
    model_params.diffusion_transformer.layers=12
```

`acoustic/trainer/trainer.py` calls `OmegaConf.to_yaml(cfg)` after
resolution and writes the result alongside the checkpoint as
`cfg.yaml`, so every run is reproducible from its checkpoint
directory.

## Anatomy of a training config

A single YAML covers four concerns:

```yaml
dataset:          # where the corpus lives and what flavour it is
  name: libritts
  raw_dir: dataset/libritts
  processed_dir: dataset/libritts/wavs

semantic:         # HuBERT or another content extractor
  name: hubertL9
  type: raw_hubert
  checkpoint_path: weights/hubert_base_ls960.pt
  layer: 9
  sample_rate: 16000

mel:              # diffusion target (must match vocoder input)
  name: vocos
  type: mel_spectrogram
  sample_rate: 24000
  n_fft: 1024
  hop_length: 256
  n_mels: 100

train_params:     # optimiser, scheduler, EMA, batching
  n_epochs: 10
  learning_rate: 4.5e-5
  batch_size: 2
  grad_accum_steps: 8
  ema_decay: 0.999
  frac_lengths_mask: [0.4, 0.7]   # F5-TTS-style random span masking

model_params:     # DiT architecture and multi-modal CFG dropout
  unified_dim: 256
  content_embedding_type: disc
  n_clusters: 100
  use_ecapa: true
  ecapa_dim: 128
  audio_drop_prob: 0.20
  units_drop_prob: 0.15
  ecapa_drop_prob: 0.20
  diffusion_transformer:
    mel_dim: 100
    d_input: 584
    d_model: 768
    d_ff:    3072
    layers:  16
    heads:   16
    qk_norm: true
```

## Adding a new config

1. Copy `base_v1_hubert.yaml` to a new file under `configs/`.
2. Edit the `dataset:` block to point at your processed feature root.
3. Adjust `model_params.diffusion_transformer.d_input` if you change the
   conditioning dims; the trainer will fail loudly on a mismatch.
4. Add a one-line description for it to the table at the top of this
   file.

## Adding a new extractor or vocoder

The `type:` field on `semantic:`, `mel:`, `timbre:`, and `vocoder:` is
a registry key resolved at runtime (`common/features/registry.py`,
`vocoder/factory.py`). To register a new variant:

```python
from common.features.registry import register_extractor

@register_extractor("my_new_extractor")
class MyExtractor(FeatureExtractorBase):
    def compute(self, waveform):
        ...
```

Then point a config at it with `semantic.type: my_new_extractor`.
