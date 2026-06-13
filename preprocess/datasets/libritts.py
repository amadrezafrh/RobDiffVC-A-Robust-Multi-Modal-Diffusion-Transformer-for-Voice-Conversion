"""
LibriTTS dataset preprocessor.

Implements speaker-aware audio concatenation and splitting for LibriTTS dataset.
Based on the existing preprocess.py logic, refactored to modular API.
"""

from pathlib import Path
from typing import List, Union, Dict
import torchaudio
from tqdm import tqdm
from omegaconf import DictConfig
import warnings
import logging

from ..base import DatasetPreprocessorBase
from .registry import register_preprocessor

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


@register_preprocessor("libritts")
class LibriTTSPreprocessor(DatasetPreprocessorBase):
    """LibriTTS-specific dataset preprocessor with speaker-aware processing."""
    
    def __init__(self, config: DictConfig):
        super().__init__(config)
        self.n_process = int(config.dataset.processing.n_process)

    # detect speaker from filename like 1234_xxx_yyy.wav or path parts
    def get_speaker_id(self, audio_path: Path) -> str | None:
        name = audio_path.stem
        try:
            # prefer leading digits until underscore
            spk = name.split('_')[0]
            if spk.isdigit():
                return spk
        except Exception:
            pass
        # fallback to parent directory if numeric
        try:
            for part in audio_path.parts[::-1]:
                if part.isdigit():
                    return part
        except Exception:
            return None
        return None
    
    def preprocess_dataset(self, input_dir: Union[str, Path], 
                          output_dir: Union[str, Path]) -> None:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Select files for splits (no materialisation in raw_dir)
        train_files, dev_files = self.ensure_selection(input_dir)
        splits = [("train", train_files), ("dev", dev_files)]

        logger.info(f"[Preprocess] LibriTTS processes={self.n_process}")
        logger.info(f"Input directory:  {input_dir}")
        logger.info(f"Output directory: {output_dir}")

        group_pref = str(self.config.dataset.length_fix.params.group_by)

        for split_name, file_list in splits:
            files = list(file_list)
            if not files:
                continue
            logger.info(f"[{split_name}] {len(files)} files")

            # Speaker-aware grouping if requested
            do_speaker_group = group_pref in ("speaker", "auto")
            groups: Dict[str, List[Path]] = {}
            if do_speaker_group:
                for p in files:
                    sid = self.get_speaker_id(p)
                    if sid is None and group_pref == "speaker":
                        sid = "__unknown__"
                    if sid is None:
                        sid = f"__file__::{p.stem}"
                    groups.setdefault(sid, []).append(p)
            else:
                groups = {f"__file__::{p.stem}": [p] for p in files}

            for gid, glist in tqdm(groups.items(), desc=f"{split_name}"):
                try:
                    waveforms = [self.load_audio(p) for p in glist]
                    out_chunks = self.apply_length_fix(waveforms)
                    if not out_chunks:
                        continue

                    ref = glist[0]
                    # build dest split path: processed_dir/wavs/{split}
                    dest_split_dir = output_dir / "wavs" / split_name
                    dest_split_dir.mkdir(parents=True, exist_ok=True)

                    if len(out_chunks) == 1:
                        out_path = dest_split_dir / f"{ref.stem}.wav"
                        torchaudio.save(str(out_path), out_chunks[0], self.sample_rate)
                    else:
                        for i, chunk in enumerate(out_chunks, 1):
                            out_path = dest_split_dir / f"{ref.stem}_seg{i:03d}.wav"
                            torchaudio.save(str(out_path), chunk, self.sample_rate)
                except Exception as e:
                    logger.warning(f"[{split_name}] group {gid} failed: {e}")
                    continue

        logger.info("LibriTTS preprocessing complete")
