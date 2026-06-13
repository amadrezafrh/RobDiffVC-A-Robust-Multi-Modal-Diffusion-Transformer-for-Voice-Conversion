import torch
import torch.nn as nn
import torch.nn.functional as F


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    return (
        torch.arange(max_len, device=lengths.device)
        .unsqueeze(0)
        .expand(len(lengths), -1)
        < lengths.unsqueeze(1)
    ).float()


class AdaptiveUnitsUpsampler(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        n_post_convs: int = 3,
    ):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        convs = []
        for _ in range(n_post_convs):
            convs += [nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1), nn.GELU()]
        convs.append(nn.Conv1d(hidden_dim, output_dim, 1))
        self.post = nn.Sequential(*convs)

    def forward(
        self,
        x: torch.Tensor,
        target_len: int,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        B, _, _ = x.shape
        T_max = target_len
        H = self.proj.out_features
        y_hid = x.new_zeros(B, H, T_max)
        for b in range(B):
            Tu = int((x[b].abs().sum(-1) != 0).sum())
            Tm = int(lengths[b].item())
            h = self.proj(x[b, :Tu])
            h = h.transpose(0, 1).unsqueeze(0)
            h = F.interpolate(h, size=Tm, mode="linear", align_corners=False)
            y_hid[b, :, :Tm] = h.squeeze(0)
        y = self.post(y_hid)
        mask = lengths_to_mask(lengths, T_max)
        y *= mask.unsqueeze(1)
        return y.transpose(1, 2)


class SimpleTimeDownsampler(nn.Module):
    """Linearly resample per-frame features to target lengths without losing information.
    Accepts both continuous [B, T_in, C] and discrete token [B, T_in] (int64) inputs.
    - For continuous: linear interpolation over time to T_out, then optional linear proj to out_dim.
    - For discrete: downsample by nearest neighbor on a uniform time grid, then embed to out_dim.
    Masking: after resampling, zero out positions beyond mel lengths.
    """
    def __init__(self, out_dim: int, discrete: bool = False, n_clusters: int | None = None, padding_idx: int | None = None):
        super().__init__()
        self.discrete = discrete
        self.out_dim = out_dim
        if discrete:
            assert n_clusters is not None, "n_clusters is required for discrete ECAPA"
            self.embed = nn.Embedding(num_embeddings=n_clusters + 1 if padding_idx is None else max(n_clusters + 1, padding_idx + 1), embedding_dim=out_dim, padding_idx=padding_idx)
            self.proj = nn.Identity()
        else:
            self.embed = None
            self.proj = nn.Linear(128, out_dim)  # ECAPA feature dim is 128

    def forward(self, x: torch.Tensor, target_Tmax: int, out_lengths: torch.Tensor, x_lengths: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T_in, C] if continuous else [B, T_in]
        # target_Tmax: int total output time steps (max mel length in batch)
        # out_lengths: [B] mel lengths per sample
        # x_lengths: [B] valid ECAPA lengths per sample (recommended)
        B = x.size(0)
        T_out_max = int(target_Tmax)
        if self.discrete:
            x_emb = self.embed(x.long())  # [B, T_in, out_dim]
            C = x_emb.size(-1)
            y = x_emb.new_zeros(B, C, T_out_max)
            for b in range(B):
                Tin = int(x_lengths[b].item()) if x_lengths is not None else x_emb.size(1)
                Tout_b = int(out_lengths[b].item())
                if Tin <= 1 or Tout_b <= 0:
                    continue
                src = x_emb[b, :Tin].transpose(0, 1).unsqueeze(0)  # [1, C, Tin]
                res = F.interpolate(src, size=Tout_b, mode="nearest")  # nearest preserves tokens per segment
                y[b, :, :Tout_b] = res.squeeze(0)
            y = y.transpose(1, 2)  # [B, T_out_max, C]
        else:
            # continuous 128-d -> linear proj to out_dim after resampling
            C_in = x.size(-1)
            assert C_in == 128, f"Expected ECAPA dim=128, got {C_in}"
            y = x.new_zeros(B, self.out_dim, T_out_max)
            for b in range(B):
                Tin = int(x_lengths[b].item()) if x_lengths is not None else x.size(1)
                Tout_b = int(out_lengths[b].item())
                if Tin <= 1 or Tout_b <= 0:
                    continue
                src = x[b, :Tin].transpose(0, 1).unsqueeze(0)  # [1, C_in, Tin]
                res = F.interpolate(src, size=Tout_b, mode="linear", align_corners=False)
                res = self.proj(res.transpose(1, 2)).transpose(1, 2)  # [1, out_dim, Tout_b]
                y[b, :, :Tout_b] = res.squeeze(0)
            y = y.transpose(1, 2)
        # apply mask over output time
        mask = lengths_to_mask(out_lengths, T_out_max).unsqueeze(-1)  # [B, T_out_max, 1]
        y = y * mask
        return y
