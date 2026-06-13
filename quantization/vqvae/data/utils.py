from __future__ import annotations
from typing import Any, Dict, List
import torch


def collate_frames(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    C = batch[0]["frames"].shape[-1]
    T_max = int(lengths.max().item())

    frames = torch.zeros(len(batch), T_max, C, dtype=torch.float32)
    mask = torch.zeros(len(batch), T_max, dtype=torch.bool)
    paths = []

    for i, b in enumerate(batch):
        f = b["frames"]
        T = f.shape[0]
        frames[i, :T] = f
        mask[i, :T] = True
        paths.append(b["path"])

    return {"frames": frames, "lengths": lengths, "mask": mask, "paths": paths}
