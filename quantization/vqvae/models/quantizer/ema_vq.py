from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizerEMA(nn.Module):
    """
    EnCodec-style EMA VQ with hard assignments.
    Quantizes z in R^{*, D} into K code vectors of dim D.

    Returns:
      z_q: same shape as z (STE)
      indices: LongTensor[*] with code indices
      commit_loss: scalar (unweighted)
      stats: dict with perplexity, usage
    """
    def __init__(self, code_dim: int, codebook_size: int, ema_decay: float = 0.99, eps: float = 1e-5):
        super().__init__()
        self.code_dim = code_dim
        self.K = codebook_size
        self.decay = ema_decay
        self.eps = eps

        embed = torch.randn(self.K, code_dim) * 0.1
        self.register_buffer("embeddings", embed)
        self.register_buffer("ema_embeddings", embed.clone())
        self.register_buffer("ema_cluster_size", torch.zeros(self.K))

    @torch.no_grad()
    def _ema_update(self, flat_z: torch.Tensor, indices: torch.Tensor):
        onehot = F.one_hot(indices, num_classes=self.K).type(flat_z.dtype)
        cluster_size = onehot.sum(dim=0)
        embed_sum = flat_z.transpose(0, 1) @ onehot  # [D, K]

        self.ema_cluster_size.mul_(self.decay).add_(cluster_size * (1 - self.decay))
        self.ema_embeddings.mul_(self.decay).add_(embed_sum.t() * (1 - self.decay))  # [K, D]

        n = self.ema_cluster_size + self.eps
        embed_normalized = self.ema_embeddings / n.unsqueeze(1)
        self.embeddings.copy_(embed_normalized)

    def forward(self, z: torch.Tensor):
        """
        z: [B, T, D] or [N, D]
        """
        orig_shape = z.shape
        if z.dim() == 3:
            B, T, D = z.shape
            flat_z = z.reshape(B * T, D)
        else:
            flat_z = z
            D = z.shape[-1]

        with torch.cuda.amp.autocast(enabled=False):
            flat_z32 = flat_z.float()
            emb32 = self.embeddings.float()  # [K, D]
            # L2 normalize both
            flat_z32 = F.normalize(flat_z32, p=2, dim=1)
            emb32 = F.normalize(emb32, p=2, dim=1)
            z_e = flat_z32 @ emb32.t()  # [N, K], cosine similarity
            # Use -z_e for nearest neighbor (maximize dot product)
            indices = (-z_e).argmin(dim=1)
            z_q32 = F.embedding(indices, emb32)  # [N, D]

            if self.training:
                self._ema_update(flat_z32.detach(), indices)

            commit_loss = F.mse_loss(flat_z32, z_q32.detach())

        z_q = z_q32.to(flat_z.dtype) + (flat_z - flat_z.detach())

        with torch.no_grad():
            usage = torch.bincount(indices, minlength=self.K).float()
            p = usage / (usage.sum() + 1e-9)
            entropy = -(p * (p + 1e-9).log()).sum()
            perplexity = torch.exp(entropy)
            stats = {
                "perplexity": perplexity,
                "usage_frac": (usage > 0).float().mean(),
            }

        z_q = z_q.view(*orig_shape)
        indices = indices.view(orig_shape[:-1])
        return z_q, indices, commit_loss, stats
