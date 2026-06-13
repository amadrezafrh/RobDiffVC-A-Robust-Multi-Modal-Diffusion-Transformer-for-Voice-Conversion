from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class Swish(nn.Module):
    def forward(self, x): return x * torch.sigmoid(x)


class FeedForwardModule(nn.Module):
    def __init__(self, dim: int, mult: int = 2, dropout: float = 0.0):
        super().__init__()
        hidden = dim * mult
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):  # [B, T, D]
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.gn = nn.GroupNorm(1, dim)
        self.act = Swish()
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.ln(x)
        y = y.transpose(1, 2)
        y = self.pw1(y)
        y, gate = y.chunk(2, dim=1)
        y = y * torch.sigmoid(gate)
        y = self.dw(y)
        y = self.gn(y)
        y = self.act(y)
        y = self.pw2(y)
        y = self.dropout(y)
        y = y.transpose(1, 2)
        return y


class MHABlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        y = self.ln(x)
        y, _ = self.attn(y, y, y, key_padding_mask=~key_padding_mask if key_padding_mask is not None else None,
                         need_weights=False)
        y = self.dropout(y)
        return y


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int, conv_kernel: int, dropout: float):
        super().__init__()
        self.ff1 = FeedForwardModule(dim, mult=ff_mult, dropout=dropout)
        self.mha = MHABlock(dim, heads=heads, dropout=dropout)
        self.conv = ConvModule(dim, kernel_size=conv_kernel, dropout=dropout)
        self.ff2 = FeedForwardModule(dim, mult=ff_mult, dropout=dropout)
        self.final_ln = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None):
        x = x + 0.5 * self.ff1(x)
        x = x + self.mha(x, key_padding_mask=key_padding_mask)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        x = self.final_ln(x)
        return x


class Conformer(nn.Module):
    def __init__(self, dim: int = 512, depth: int = 4, heads: int = 8, conv_kernel: int = 7, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            ConformerBlock(dim, heads, ff_mult, conv_kernel, dropout) for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        return x
