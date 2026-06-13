from __future__ import annotations
from dataclasses import dataclass
from glob import glob
from typing import List, Dict, Any
import random

import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader


@dataclass
class WaveCropCfg:
    frame_crop_min: int  # in feature frames (will map to samples via hop)
    frame_crop_max: int
    hop_length: int = 160  # assuming 10ms @16k if later alignment needed


def _scan_split(glob_pattern: str) -> List[str]:
    paths = glob(glob_pattern, recursive=True)
    paths = sorted([p for p in paths if p.lower().endswith('.wav')])
    return paths


class WavDataset(Dataset):
    def __init__(self, files: List[str], crop_cfg: WaveCropCfg, sample_rate: int = 16000):
        self.files = files
        self.crop = crop_cfg
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.files)

    def _random_crop(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [T]
        if self.crop.frame_crop_max <= 0:
            return wav
        # Convert frame limits to samples (rough; frames * hop)
        min_samps = self.crop.frame_crop_min * self.crop.hop_length
        max_samps = self.crop.frame_crop_max * self.crop.hop_length
        T = wav.shape[0]
        if T <= min_samps:
            return wav
        L = random.randint(min_samps, min(max_samps, T))
        if L >= T:
            return wav
        start = random.randint(0, T - L)
        return wav[start:start+L]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        path = self.files[idx]
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=False)
        else:
            wav = wav.squeeze(0)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = self._random_crop(wav)
        return {"wav": wav, "length": wav.shape[0], "path": path}


def collate_wav(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    lengths = torch.tensor([b['length'] for b in batch], dtype=torch.long)
    T_max = int(lengths.max())
    wavs = torch.zeros(len(batch), T_max, dtype=torch.float32)
    mask = torch.zeros(len(batch), T_max, dtype=torch.bool)
    paths = []
    for i, b in enumerate(batch):
        w = b['wav']
        L = w.shape[0]
        wavs[i, :L] = w
        mask[i, :L] = True
        paths.append(b['path'])
    return {"wav": wavs, "lengths": lengths, "mask": mask, "paths": paths}


def make_dataloader(split: str, train_glob: str, dev_glob: str, sample_rate: int, frame_crop_min: int, frame_crop_max: int, batch_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
    assert split in {"train", "dev"}
    files = _scan_split(train_glob if split == 'train' else dev_glob)
    if len(files) == 0:
        raise RuntimeError(f"No wav files found for split={split}")
    ds = WavDataset(files, WaveCropCfg(frame_crop_min, frame_crop_max), sample_rate=sample_rate)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=(split=='train'), num_workers=num_workers, pin_memory=pin_memory, drop_last=(split=='train'), collate_fn=collate_wav, persistent_workers=(num_workers>0))
    return loader
