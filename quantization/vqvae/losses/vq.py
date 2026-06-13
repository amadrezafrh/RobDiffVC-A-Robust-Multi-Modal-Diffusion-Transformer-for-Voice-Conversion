from __future__ import annotations
import torch


def diversity_loss_from_indices(indices_list, codebook_size: int) -> torch.Tensor:
    if len(indices_list) == 0:
        return torch.tensor(0.0)
    counts = None
    for idx in indices_list:
        flat = idx.reshape(-1)
        c = torch.bincount(flat, minlength=codebook_size).float().to(idx.device)
        counts = c if counts is None else counts + c
    p = counts / (counts.sum() + 1e-9)
    u = torch.full_like(p, 1.0 / p.numel())
    kl = (p * (p.add(1e-9).log() - u.add(1e-9).log())).sum()
    return kl
