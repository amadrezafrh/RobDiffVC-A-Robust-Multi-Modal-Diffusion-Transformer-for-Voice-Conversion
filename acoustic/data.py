import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from torch.utils.data import Sampler
import logging

logger = logging.getLogger(__name__)


def mask_from_start_end_indices(seq_len, start, end):
    max_seq_len = seq_len.max().item()
    seq = torch.arange(max_seq_len, device=start.device).long()
    start_mask = seq[None, :] >= start[:, None]
    end_mask = seq[None, :] < end[:, None]
    return start_mask & end_mask


def mask_from_frac_lengths(seq_len, frac_lengths):
    lengths = (frac_lengths * seq_len).long()
    max_start = seq_len - lengths
    rand = torch.rand_like(frac_lengths)
    start = (max_start * rand).long().clamp(min=0)
    end = start + lengths
    return mask_from_start_end_indices(seq_len, start, end)


class SingleAudioDataset(Dataset):
    """Single-file dataset supporting continuous HuBERT or discrete tokens and optional ECAPA features."""
    def __init__(
        self,
        root: Path,
        train: bool = True,
        dataset_type: str = "libritts",
        frac_lengths_mask: Tuple[float, float] = (0.7, 1.0),
        content_embedding_type: str = "cont",
        n_clusters: int = 100,
        processed_dir: Path | None = None,
        use_ecapa: bool = False,
        ecapa_discrete: bool = False,
    ):
        super().__init__()
        self.train = train
        self.dataset_type = dataset_type.lower()
        self.frac_lengths_mask = frac_lengths_mask
        self.content_embedding_type = content_embedding_type
        self.n_clusters = n_clusters
        self.padding_token = n_clusters if content_embedding_type == "disc" else 0
        self.use_ecapa = use_ecapa
        self.ecapa_discrete = ecapa_discrete
        self.ecapa_padding_token = 0  # will not be used in collate since we won't pad ecapa directly

        split = "train" if train else "dev"
        base = Path(processed_dir) if processed_dir is not None else Path(root) / "libritts-split"
        self.mels_dir = base / "mels" / split
        self.units_dir = base / ("huberts" if content_embedding_type == "cont" else f"discrete{n_clusters}") / split
        self.ecapa_dir = base / "ecapa" / split if self.use_ecapa else None

        if not self.mels_dir.exists():
            raise FileNotFoundError(f"Mels directory not found: {self.mels_dir}")
        if not self.units_dir.exists():
            raise FileNotFoundError(f"Units directory not found: {self.units_dir}")
        if self.use_ecapa and (self.ecapa_dir is None or not self.ecapa_dir.exists()):
            raise FileNotFoundError(f"ECAPA directory not found: {self.ecapa_dir}")

        self.audio_files = []

        for speaker_dir in self.mels_dir.glob("*"):
            if not speaker_dir.is_dir():
                continue
            files = list(speaker_dir.rglob("*.npy"))
            rel_files = [f.relative_to(self.mels_dir).with_suffix("") for f in files]
            self.audio_files.extend(rel_files)

        # files = list(self.mels_dir.rglob("*.npy"))
        # rel_files = [f.relative_to(self.mels_dir).with_suffix("") for f in files]
        # self.audio_files.extend(rel_files)

        random.shuffle(self.audio_files)
        self.durations = self._compute_durations()

    def _compute_durations(self):
        logger.info(f"durations_start files={len(self.audio_files)}")
        file_sizes = []
        for audio_path in self.audio_files:
            audio_file = self.mels_dir / f"{audio_path}.npy"
            try:
                file_size = audio_file.stat().st_size
                file_sizes.append(file_size)
            except Exception:
                file_sizes.append(1000000)
        sample_indices = list(range(0, len(self.audio_files), max(1, len(self.audio_files) // 100)))[:50]
        ratios = []
        for idx in sample_indices:
            audio_path = self.audio_files[idx]
            audio_file = self.mels_dir / f"{audio_path}.npy"
            try:
                mel = np.load(audio_file, mmap_mode='r')
                duration = mel.shape[1]
                if file_sizes[idx] > 0:
                    ratios.append(duration / file_sizes[idx])
            except Exception:
                continue
        avg_ratio = np.mean(ratios) if ratios else 1e-4
        durations = [max(1, int(size * avg_ratio)) for size in file_sizes]
        logger.info(f"durations_done avg_ratio={avg_ratio:.2e}")
        return np.array(durations)

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, index):
        audio_path = self.audio_files[index]
        mel = torch.from_numpy(np.load(self.mels_dir / f"{audio_path}.npy")).T
        units_data = np.load(self.units_dir / f"{audio_path}.npy")
        if self.content_embedding_type == "cont":
            units = torch.from_numpy(units_data)
        else:
            units = torch.from_numpy(units_data).long()
        sample = {
            "mel": mel,
            "units": units,
            "mel_len": mel.size(0),
            "units_len": units.size(0),
            "content_type": self.content_embedding_type,
        }
        if self.use_ecapa:
            ecapa_np = np.load(self.ecapa_dir / f"{audio_path}.npy")
            if self.ecapa_discrete:
                ecapa = torch.from_numpy(ecapa_np).long()
            else:
                # expect [..., 128]; ensure [T, 128]
                if ecapa_np.ndim == 2 and ecapa_np.shape[0] == 128 and ecapa_np.shape[1] != 128:
                    ecapa_np = ecapa_np.T
                ecapa = torch.from_numpy(ecapa_np).float()
            sample.update({
                "ecapa": ecapa,
                "ecapa_len": ecapa.size(0),
            })
        return sample

    def pad_collate(self, batch):
        # batch is list of dicts
        mels = [b["mel"] for b in batch]
        units = [b["units"] for b in batch]
        mels = pad_sequence(list(mels), batch_first=True)
        units = pad_sequence(list(units), batch_first=True, padding_value=self.padding_token)
        mel_lengths = torch.tensor([b["mel_len"] for b in batch])
        out = [mels, units, mel_lengths]
        if self.use_ecapa:
            # Do NOT pad to mel length here; model downsampler will resample.
            # However, to keep DataLoader simple, we still pad ecapa to max ecapa length in batch.
            ecapas = [b["ecapa"] for b in batch]
            if self.ecapa_discrete:
                ecapa_pad = pad_sequence(ecapas, batch_first=True, padding_value=0)
            else:
                # continuous [T, 128]
                C = ecapas[0].size(-1)
                ecapa_pad = pad_sequence(ecapas, batch_first=True)  # pads on T
            ecapa_lengths = torch.tensor([b["ecapa_len"] for b in batch])
            out.extend([ecapa_pad, ecapa_lengths])
        return tuple(out)

    def get_frame_len(self, index):
        if hasattr(self, 'durations') and index < len(self.durations):
            return int(self.durations[index])
        audio_path = self.audio_files[index]
        audio_file = self.mels_dir / f"{audio_path}.npy"
        mel = np.load(audio_file, mmap_mode='r')
        return mel.shape[1]


def prepare_flow_matching_inputs(
    mel,
    mel_lengths,
    frac_lengths_mask=(0.7, 1.0),
    training=True,
    prompt_lengths_mel=None,
):
    B, T, D = mel.shape
    device = mel.device
    x1 = mel
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=device)
    t_expanded = t.unsqueeze(-1).unsqueeze(-1)
    x_t = (1 - t_expanded) * x0 + t_expanded * x1
    if training:
        frac_lengths = torch.zeros(B, device=device).uniform_(*frac_lengths_mask)
        loss_mask = mask_from_frac_lengths(mel_lengths, frac_lengths)
        if loss_mask.shape[1] < T:
            loss_mask = F.pad(loss_mask, (0, T - loss_mask.shape[1]), value=False)
        cond = torch.where(loss_mask.unsqueeze(-1), torch.zeros_like(mel), mel)
    else:
        if prompt_lengths_mel is None:
            prompt_lengths_mel = (mel_lengths * 0.3).long()
        loss_mask = torch.arange(T, device=device).unsqueeze(0) >= prompt_lengths_mel.unsqueeze(1)
        cond = torch.zeros_like(mel)
        for i in range(B):
                prompt_len = prompt_lengths_mel[i]
                cond[i, :prompt_len] = mel[i, :prompt_len]
    seq_mask = torch.arange(T, device=device).unsqueeze(0) < mel_lengths.unsqueeze(1)
    loss_mask = loss_mask & seq_mask
    u_t = x1 - x0
    return cond, x_t, t, u_t, loss_mask


class DynamicBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        sampler: Sampler[int],
        frames_threshold: int,
        max_samples=0,
        random_seed=None,
        drop_residual: bool = False
    ):
        self.sampler = sampler
        self.frames_threshold = frames_threshold
        self.max_samples = max_samples
        self.random_seed = random_seed
        self.epoch = 0
        data_source = self.sampler.data_source
        if hasattr(data_source, 'durations'):
            logger.info(f"batches_source=precomputed frames_threshold={frames_threshold} max_samples={max_samples}")
            durations = data_source.durations
            indices = [(idx, int(durations[idx])) for idx in range(len(durations))]
            indices.sort(key=lambda x: x[1])
        else:
            logger.info(f"batches_source=on_the_fly frames_threshold={frames_threshold} max_samples={max_samples}")
            indices = []
            for idx in self.sampler:
                frame_len = data_source.get_frame_len(idx) if hasattr(data_source, 'get_frame_len') else 100
                indices.append((idx, frame_len))
            indices.sort(key=lambda x: x[1])
        batches = []
        batch = []
        batch_frames = 0
        for idx, frame_len in indices:
            if batch_frames + frame_len <= self.frames_threshold and (max_samples == 0 or len(batch) < max_samples):
                batch.append(idx)
                batch_frames += frame_len
            else:
                if len(batch) > 0:
                    batches.append(batch)
                if frame_len <= self.frames_threshold:
                    batch = [idx]
                    batch_frames = frame_len
                else:
                    batch = []
                    batch_frames = 0
        if not drop_residual and len(batch) > 0:
            batches.append(batch)
        logger.info(f"batches_created count={len(batches)} frames_threshold={frames_threshold} max_samples={max_samples}")
        self.batches = batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        if self.random_seed is not None:
            import random
            random.seed(self.random_seed + self.epoch)
            batches = self.batches.copy()
            random.shuffle(batches)
        else:
            batches = self.batches
        return iter(batches)

    def __len__(self):
        return len(self.batches)


def create_dataset_from_config(cfg, train=True):
    model_params = cfg.get('model_params')
    content_embedding_type = model_params.get('content_embedding_type', 'cont')
    n_clusters = model_params.get('n_clusters')
    # ECAPA flags
    use_ecapa = bool(model_params.get('use_ecapa', False))
    ecapa_discrete = bool(model_params.get('ecapa_discrete', False))

    train_params = cfg.get('train_params')
    frac_lengths_mask = train_params.get('frac_lengths_mask')
    # Resolve processed_dir (absolute path if needed)
    ds_cfg = cfg.get('dataset', {})
    processed_dir = Path(ds_cfg.get('processed_dir', './dataset/libritts-split'))
    dataset = SingleAudioDataset(
        root=Path("./dataset"),
        train=train,
        dataset_type=str(ds_cfg.get('name', 'libritts')),
        frac_lengths_mask=tuple(frac_lengths_mask),
        content_embedding_type=content_embedding_type,
        n_clusters=n_clusters,
        processed_dir=processed_dir,
        use_ecapa=use_ecapa,
        ecapa_discrete=ecapa_discrete,
    )
    split = 'train' if train else 'dev'
    logger.info(
        f"split={split} type={content_embedding_type} clusters={n_clusters} pad={dataset.padding_token} "
        f"units_dir={dataset.units_dir} use_ecapa={use_ecapa} ecapa_discrete={ecapa_discrete} samples={len(dataset)}"
    )
    return dataset
