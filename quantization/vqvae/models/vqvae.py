from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders.frame_encoder import FrameEncoder
from .quantizer.ema_vq import VectorQuantizerEMA
from .decoders.conformer import Conformer
from ..features.ecapa_embedder import ECAPAEmbedder


class VQVAE(nn.Module):
    """
    Encoder -> single codebook VQ -> temporal decoder -> projection to input dim
    Matches RVQAutoEncoder API: forward returns (recon, losses, indices_list, stats)
    where indices_list is a list with one LongTensor [B,T].
    """
    def __init__(
        self,
        dim_in: int = 128,
        dim_latent: int = 128,
        codebook_size: int = 256,
        ema_decay: float = 0.99,
        decoder_type: str = "conformer",
        conformer_cfg: Optional[Dict] = None,
        use_embedder: bool = False,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.use_embedder = use_embedder
        if self.use_embedder:
            self.embedder = ECAPAEmbedder(device='cuda' if torch.cuda.is_available() else 'cpu')
            dim_in = self.embedder.feature_dim
        self.encoder = FrameEncoder(dim_in=dim_in, dim_latent=dim_latent, conv_dropout=0.0)
        self.vq = VectorQuantizerEMA(code_dim=dim_latent, codebook_size=codebook_size, ema_decay=ema_decay)
        if decoder_type != "conformer":
            raise ValueError("Only 'conformer' decoder is implemented.")
        conf = conformer_cfg or {}
        self.decoder = Conformer(
            dim=dim_latent,
            depth=int(conf.get("depth", 2)),
            heads=int(conf.get("heads", 4)),
            conv_kernel=int(conf.get("conv_kernel", 7)),
            ff_mult=int(conf.get("ff_mult", 2)),
            dropout=float(conf.get("dropout", 0.0)),
        )
        self.proj_out = nn.Linear(dim_latent, dim_in)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        if self.use_embedder:
            # x expected as raw wav [B, T] when using embedder
            if x.dim() == 3:
                # Provided [B,T,C] mistakenly; collapse last if mono
                if x.shape[-1] == 1:
                    x = x.squeeze(-1)
                else:
                    raise ValueError("Expected wav [B,T] when use_embedder=True")
            with torch.no_grad():
                frames = self.embedder(x)  # [B,Tf,C]
            mask = torch.ones(frames.shape[0], frames.shape[1], dtype=torch.bool, device=frames.device)
            x = frames

        z = self.encoder(x)
        z_q, indices, commit_loss, qstats = self.vq(z)             # [B,T,D], [B,T]
        h = self.decoder(z_q, key_padding_mask=mask)
        recon = self.proj_out(h)

        if mask is not None:
            diff2 = (recon - x) ** 2
            loss_recon = (diff2.sum(dim=-1) * mask.float()).sum() / (mask.float().sum() * x.shape[-1] + 1e-9)
        else:
            loss_recon = F.mse_loss(recon, x)

        losses = {"recon": loss_recon, "commit": commit_loss}
        stats = {"perplexity": qstats["perplexity"], "usage_frac": qstats["usage_frac"], "n_active": 1}
        return recon, losses, [indices], stats
