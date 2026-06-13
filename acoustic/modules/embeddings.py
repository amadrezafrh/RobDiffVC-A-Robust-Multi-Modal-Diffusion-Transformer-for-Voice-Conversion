import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, freq_embed_dim: int = 256):
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(freq_embed_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.dim() > 1:
            timestep = timestep.squeeze(-1)
        time_hidden = self.time_embed(timestep)
        time_hidden = time_hidden.to(timestep.dtype)
        return self.time_mlp(time_hidden)


class ConvPositionEmbedding(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31, groups: int = 16):
        super().__init__()
        assert kernel_size % 2 != 0
        assert dim % groups == 0
        self.conv1d = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=kernel_size // 2),
            nn.Mish(),
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=kernel_size // 2),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            x = x.masked_fill(~mask[..., None], 0.0)
        x = x.permute(0, 2, 1)
        x = self.conv1d(x)
        out = x.permute(0, 2, 1)
        if mask is not None:
            out = out.masked_fill(~mask[..., None], 0.0)
        return out


class InputEmbedding(nn.Module):
    """Combine x_t, masked_mel, aligned units, and optional ECAPA features with explicit CFG semantics.
    - Task masking: masked_mel/ecapa are zeroed on target span (loss_mask == True).
    - CFG masking: when a modality is dropped, replace entire sequence by a learned null (or zeros).
    - Presence flags (audio_present, units_present, ecapa_present) disambiguate intentional absence.
    """
    def __init__(self, mel_dim: int, units_dim: int, out_dim: int, ecapa_dim: int = 0, use_learned_null: bool = True):
        super().__init__()
        self.ecapa_dim = ecapa_dim or 0
        self.use_learned_null = bool(use_learned_null)
        # +3 for presence flags
        in_dim = mel_dim * 2 + units_dim + (self.ecapa_dim if self.ecapa_dim else 0) + 3
        self.proj = nn.Linear(in_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(dim=out_dim)
        # Learned null tokens
        if self.use_learned_null:
            self.null_mel = nn.Parameter(torch.zeros(1, 1, mel_dim))
            self.null_units = nn.Parameter(torch.zeros(1, 1, units_dim))
            self.null_ecapa = nn.Parameter(torch.zeros(1, 1, self.ecapa_dim)) if self.ecapa_dim else None
        else:
            self.null_mel = None
            self.null_units = None
            self.null_ecapa = None

    def _maybe_null(self, x: torch.Tensor, drop: bool, null_param: torch.Tensor | None) -> torch.Tensor:
        if not drop:
            return x
        if self.use_learned_null and null_param is not None:
            return null_param.expand(x.size(0), x.size(1), -1).to(dtype=x.dtype, device=x.device)
        return torch.zeros_like(x)

    def forward(
        self,
        x_t: torch.Tensor,
        masked_mel: torch.Tensor,
        units_aligned: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        drop_audio_cond: bool = False,
        drop_units: bool = False,
        drop_ecapa: bool = False,
        ecapa_aligned: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = x_t.shape[:2]
        device = x_t.device
        dtype = x_t.dtype

        # Ensure ecapa tensor exists if ecapa path is enabled
        if self.ecapa_dim and ecapa_aligned is None:
            ecapa_aligned = torch.zeros(B, T, self.ecapa_dim, device=device, dtype=dtype)

        # Task masking: zero out masked_mel/ecapa in target span (loss_mask == True), keep prompt as-is
        if loss_mask is not None:
            inv = (~loss_mask).unsqueeze(-1)
            masked_mel = masked_mel * inv.to(masked_mel.dtype)
            if self.ecapa_dim:
                ecapa_aligned = ecapa_aligned * inv.to(ecapa_aligned.dtype)

        # CFG masking: replace entire sequence for dropped modalities
        masked_mel = self._maybe_null(masked_mel, drop_audio_cond, self.null_mel)
        units_aligned = self._maybe_null(units_aligned, drop_units, self.null_units)
        if self.ecapa_dim:
            ecapa_aligned = self._maybe_null(ecapa_aligned, drop_ecapa, self.null_ecapa)

        # Presence flags
        audio_present = torch.full((B, T, 1), 0.0 if drop_audio_cond else 1.0, device=device, dtype=dtype)
        units_present = torch.full((B, T, 1), 0.0 if drop_units else 1.0, device=device, dtype=dtype)
        ecapa_present = torch.full((B, T, 1), 0.0 if (drop_ecapa or not self.ecapa_dim) else 1.0, device=device, dtype=dtype)

        # Concatenate inputs: x_t, masked_mel, units, [ecapa], flags
        cat_list = [x_t, masked_mel, units_aligned]
        if self.ecapa_dim:
            cat_list.append(ecapa_aligned)
        cat_list.extend([audio_present, units_present, ecapa_present])

        x = self.proj(torch.cat(cat_list, dim=-1))
        x = self.conv_pos_embed(x) + x
        return x
