from __future__ import annotations
import os
from pathlib import Path
import torch
import torch.nn as nn
from speechbrain.inference.speaker import EncoderClassifier

class ECAPAEmbedder(nn.Module):
    """Frozen ECAPA up to tdnn (pre-pooling) returning frame features [B, T, C]."""
    def __init__(self, device: str = 'cuda', output_dim: int | None = None):
        super().__init__()
        # Resolve save dir relative to original CWD if running under Hydra
        base_dir = Path(os.environ.get("HYDRA_ORIGINAL_CWD", str(Path.cwd())))
        save_dir = base_dir / "weights" / "ecapa"
        save_dir.mkdir(parents=True, exist_ok=True)
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
            savedir=str(save_dir),
        )
        self.classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad = False
        # Inspect tdnn block output channels by running a dummy forward later if needed
        self._output_dim_override = output_dim

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: [B, T]
        Returns frames [B, T_f, C]
        """
        with torch.no_grad():
            # Re-run internal forward to capture pre-ASP features without hooks by tapping into modules.
            # Simpler: run encode_batch then fetch internal attribute representing frames (not exposed => fallback hook style) 
            # For simplicity here we approximate by using the internal representation before pooling by registering a temporary hook.
            frames_list = []
            def _hook(module, inp, out):
                frames_list.append(out.detach())  # [B, C, T]
            h = self.classifier.mods.embedding_model.mfa.register_forward_hook(_hook)
            _ = self.classifier.encode_batch(wav)
            h.remove()
            if not frames_list:
                raise RuntimeError("Failed to capture ECAPA intermediate frames")
            x = frames_list[0]  # [B, C, T]
        x = x.permute(0, 2, 1).contiguous()  # [B, T, C]
        if self._output_dim_override is not None and x.shape[-1] != self._output_dim_override:
            # optionally project
            proj = getattr(self, '_proj', None)
            if proj is None:
                self._proj = nn.Linear(x.shape[-1], self._output_dim_override, bias=False)
                for p in self._proj.parameters():
                    p.requires_grad = False
            x = self._proj(x)
        return x

    @property
    def feature_dim(self) -> int:
        if self._output_dim_override is not None:
            return self._output_dim_override
        # Fallback: typical channel count is 3072 or 192; use runtime detection if possible
        return 3072
