"""Common filesystem utilities.

Provides helpers shared across packages (mel, semantic, preprocess...).
"""
from __future__ import annotations
from pathlib import Path
from typing import Sequence, List, Union

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a")

__all__ = ["AUDIO_EXTS", "list_audio_files"]

def list_audio_files(root: Union[str, Path], exts: Sequence[str] = AUDIO_EXTS) -> List[Path]:
    """Recursively list audio files.

    Args:
        root: Root directory.
        exts: Extensions to include.
    Returns:
        Sorted list of Path objects.
    """
    root = Path(root)
    files: List[Path] = []
    for ext in exts:
        files.extend(root.rglob(f"*{ext}"))
    return sorted(files)
