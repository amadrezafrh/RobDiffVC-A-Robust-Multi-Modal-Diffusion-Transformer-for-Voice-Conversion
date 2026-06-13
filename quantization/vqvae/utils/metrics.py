from __future__ import annotations
import torch


def snr_db(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    err2 = (x - y) ** 2
    sig2 = x ** 2
    if mask is not None:
        m = mask.float().unsqueeze(-1)
        err = (err2 * m).sum()
        sig = (sig2 * m).sum() + 1e-9
    else:
        err = err2.sum()
        sig = sig2.sum() + 1e-9
    return float(10.0 * torch.log10(sig / (err + 1e-9)))
