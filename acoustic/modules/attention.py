import torch
import torch.nn as nn
import torch.nn.functional as F
from rotary_embedding_torch import RotaryEmbedding

from .norms import RMSNorm

class MultiHeadAttentionBlock(nn.Module):
    """Multi-head attention with optional RoPE and QK RMSNorm."""
    def __init__(self, d_model: int, heads: int, dropout: float = 0.1, use_rope: bool = True, qk_norm: bool = True):
        super().__init__()
        assert d_model % heads == 0
        self.heads = heads
        self.d_k = d_model // heads
        self.use_rope = use_rope
        self.qk_norm = qk_norm

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.d_k, eps=1e-6)
            self.k_norm = RMSNorm(self.d_k, eps=1e-6)
        else:
            self.q_norm = None
            self.k_norm = None

        self.dropout = nn.Dropout(dropout)
        if self.use_rope:
            self.rope = RotaryEmbedding(dim=self.d_k)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T_q, _ = q.size()
        T_k = k.size(1)

        query = self.w_q(q).view(B, T_q, self.heads, self.d_k).transpose(1, 2)
        key   = self.w_k(k).view(B, T_k, self.heads, self.d_k).transpose(1, 2)
        value = self.w_v(v).view(B, T_k, self.heads, self.d_k).transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
        if self.k_norm is not None:
            key = self.k_norm(key)

        if self.use_rope:
            query = self.rope.rotate_queries_or_keys(query)
            key   = self.rope.rotate_queries_or_keys(key)

        attn_mask = None
        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(1).expand(B, self.heads, query.shape[-2], key.shape[-2])

        if hasattr(F, 'scaled_dot_product_attention'):
            attn = F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=False,
            )
        else:
            scale = self.d_k ** -0.5
            scores = torch.matmul(query, key.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            attn = torch.matmul(attn, value)

        x = attn.transpose(1, 2).contiguous().view(B, T_q, self.heads * self.d_k)
        x = self.w_o(x)

        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x
