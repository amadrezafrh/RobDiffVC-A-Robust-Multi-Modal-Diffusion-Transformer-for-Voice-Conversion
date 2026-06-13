"""Logging helpers for aligned progress & validation metrics."""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Dict

_PROGRESS_LAYOUT: List[Tuple[str, int]] = [
    ("epoch_batch", 11), ("batch_if", 12), ("drift", 10), ("epoch_if_so_far", 15)
]
_VAL_LAYOUT: List[Tuple[str, int]] = [
    ("epoch_batch", 11), ("val_if", 12), ("val_ppx", 10), ("epoch_if", 12), ("rel_gain", 10), ("rel_gain_val", 13)
]

__all__ = [
    "_PROGRESS_LAYOUT", "_VAL_LAYOUT", "format_progress_line", "format_val_line", "init_logs"
]

def _format_line(kv: Dict[str, str], layout: List[Tuple[str, int]]) -> str:
    return " ".join(f"{k}={str(kv.get(k, '')):<{w}}" for k, w in layout).rstrip() + "\n"

def format_progress_line(kv: Dict[str, str]) -> str:
    return _format_line(kv, _PROGRESS_LAYOUT)

def format_val_line(kv: Dict[str, str]) -> str:
    return _format_line(kv, _VAL_LAYOUT)

def init_logs(progress_path: Path, val_path: Path) -> None:
    for p in (progress_path, val_path):
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass
    header_cols = " ".join(f"{k}={'':<{w-1}}" for k, w in _PROGRESS_LAYOUT)
    val_header_cols = " ".join(f"{k}={'':<{w-1}}" for k, w in _VAL_LAYOUT)
    progress_path.write_text(
        "# streaming kmeans progress log (training only)\n# aligned columns\n" + header_cols + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "# streaming kmeans validation log\n# aligned columns\n" + val_header_cols + "\n",
        encoding="utf-8",
    )
