"""Generic feature dumping utilities (shared).

Mirrors previous mel FeatureDumper but generic.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Union, List
import logging
import numpy as np
import traceback
from tqdm.auto import tqdm
import torch

logger = logging.getLogger(__name__)

class FeatureDumper:
    def __init__(self, extractor, suffix: str | None = None, preserve_tree: bool = False, base_dir: Union[str, Path] | None = None):
        self.extractor = extractor
        self.suffix = suffix or getattr(extractor, 'suffix', '.npy')
        self.failures: List[str] = []
        self.preserve_tree = preserve_tree
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def dump(self, audio_paths: Iterable[Union[str, Path]], output_dir: Union[str, Path], show_progress: bool = True) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        iterator = list(audio_paths)
        if show_progress:
            iterator = tqdm(
                iterator,
                desc=f"extract:{getattr(self.extractor,'name','feat')}",
                dynamic_ncols=True,
                smoothing=0.1,
                mininterval=0.2,
                leave=False,
            )
        for ap in iterator:
            ap = Path(ap)
            try:
                if self.preserve_tree and self.base_dir is not None:
                    rel = ap.relative_to(self.base_dir)
                    out_full = (output_dir / rel).with_suffix(self.suffix)
                    out_full.parent.mkdir(parents=True, exist_ok=True)
                    target_path = out_full
                else:
                    target_path = output_dir / ap.with_suffix(self.suffix).name
                feat = self.extractor.extract_file(ap)
                # Squeeze batch dim if batch size is 1 for backward compatibility
                if isinstance(feat, torch.Tensor) and feat.dim() == 3 and feat.shape[0] == 1:
                    feat = feat.squeeze(0)
                elif isinstance(feat, np.ndarray) and feat.ndim == 3 and feat.shape[0] == 1:
                    feat = np.squeeze(feat, axis=0)
                if hasattr(feat, 'numpy'):
                    arr = feat.detach().cpu().numpy() if hasattr(feat, 'detach') else feat.numpy()
                else:
                    arr = np.asarray(feat)
                np.save(target_path, arr)
            except Exception as e:
                tb = traceback.format_exc()
                self.failures.append(f"{ap}: {e}\n{tb}")
        if self.failures:
            logger.error(f"{len(self.failures)} extraction failures; writing failures.log")
            (output_dir / 'failures.log').write_text("\n".join(self.failures))
