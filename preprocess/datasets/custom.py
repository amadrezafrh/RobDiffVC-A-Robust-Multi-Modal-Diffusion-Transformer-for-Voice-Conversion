"""
Custom dataset preprocessor.

Simple preprocessing for custom datasets without speaker information.
Only filters audio by duration without concatenation.
"""

from pathlib import Path
from typing import List, Union
import torchaudio
from tqdm import tqdm
from omegaconf import DictConfig
import warnings
import logging

from ..base import DatasetPreprocessorBase
from .registry import register_preprocessor

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


@register_preprocessor("custom")
class CustomPreprocessor(DatasetPreprocessorBase):
    """Custom dataset preprocessor for user-provided datasets."""
    
    def __init__(self, config: DictConfig):
        super().__init__(config)
    
    def preprocess_dataset(self, input_dir: Union[str, Path], 
                          output_dir: Union[str, Path]) -> None:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Select files without modifying raw_dir
        train_files, dev_files = self.ensure_selection(input_dir)
        splits = [("train", train_files), ("dev", dev_files)]

        for split_name, files in splits:
            files = list(files)
            if not files:
                continue
            logger.info(f"[{split_name}] {len(files)} files")

            dest_split_dir = output_dir / "wavs" / split_name
            dest_split_dir.mkdir(parents=True, exist_ok=True)

            for path in tqdm(files, desc=f"{split_name}"):
                try:
                    w = self.load_audio(path)
                    out_chunks = self.apply_length_fix([w])
                    if not out_chunks:
                        continue
                    if len(out_chunks) == 1:
                        out_path = dest_split_dir / f"{path.stem}.wav"
                        torchaudio.save(str(out_path), out_chunks[0], self.sample_rate)
                    else:
                        for i, chunk in enumerate(out_chunks, 1):
                            out_path = dest_split_dir / f"{path.stem}_seg{i:03d}.wav"
                            torchaudio.save(str(out_path), chunk, self.sample_rate)
                except Exception as e:
                    logger.warning(f"[{split_name}] file {path.name} failed: {e}")
                    continue

        logger.info("Custom dataset preprocessing complete")
