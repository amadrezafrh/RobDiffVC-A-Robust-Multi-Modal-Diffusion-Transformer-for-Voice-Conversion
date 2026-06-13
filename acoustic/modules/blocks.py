import torch
import torch.nn as nn
from .ff import FeedForward
from .attention import MultiHeadAttentionBlock
from .norms import AdaLayerNorm

class DiTBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float = 0.1, qk_norm: bool = True):
        super().__init__()
        self.attn_norm = AdaLayerNorm(d_model)
        self.attn = MultiHeadAttentionBlock(
            d_model, n_heads,
            dropout=dropout,
            use_rope=True,
            qk_norm=qk_norm,
        )
        self.ff_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, t_embed: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, emb=t_embed)
        attn_output = self.attn(norm, norm, norm, mask=mask)
        x = x + gate_msa.unsqueeze(1) * attn_output
        norm = self.ff_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff_output = self.ffn(norm)
        x = x + gate_mlp.unsqueeze(1) * ff_output
        return x
