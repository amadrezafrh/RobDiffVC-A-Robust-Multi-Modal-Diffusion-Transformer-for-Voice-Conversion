from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.dw = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)  # [B, C, T]
        y = self.pw(F.gelu(self.dw(x)))
        y = self.norm(y)
        y = F.gelu(y)
        y = self.dropout(y)
        y = y.transpose(1, 2)
        return y


class FrameEncoder(nn.Module):
    """
    Simple per-frame projection + light temporal conv residual stack.
    Default dims adapted for 128-D inputs.
    """
    def __init__(self, dim_in: int = 3072, dim_latent: int = 512, conv_dropout: float = 0.1):
        super().__init__()
        hidden1 = max(1024, dim_in // 2)
        hidden2 = max(1024, dim_latent * 2)
        self.norm = nn.LayerNorm(dim_in)
        self.fc1 = nn.Linear(dim_in, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, dim_latent)
        self.post_norm = nn.LayerNorm(dim_latent)
        self.dropout = nn.Dropout(conv_dropout)
        self.temporal = nn.Sequential(
            DepthwiseConvBlock(dim_latent, kernel_size=5, dilation=1, dropout=conv_dropout),
            DepthwiseConvBlock(dim_latent, kernel_size=5, dilation=2, dropout=conv_dropout),
            DepthwiseConvBlock(dim_latent, kernel_size=7, dilation=4, dropout=conv_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = F.gelu(self.fc2(x))
        x = self.dropout(x)
        x = F.gelu(self.fc3(x))
        x = self.post_norm(x)
        x = x + self.temporal(x)
        return x
