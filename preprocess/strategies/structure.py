"""
Structure utilities for preprocessing datasets.

- ensure_wavs_tree: ensure raw_dir has wavs/train and wavs/dev according to config
- discover_audio_files: glob for supported audio files
- build_split: generic splitting based on config (ratio, sample_count, speaker_count)
"""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import random
import shutil

SUPPORTED_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def discover_audio_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for ext in SUPPORTED_EXTS:
        files.extend(root.rglob(f"*{ext}"))
    return files


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _symlink_or_copy(src: Path, dst: Path, mode: str = "symlink") -> None:
    ensure_dir(dst.parent)
    if mode == "symlink":
        if dst.exists() or dst.is_symlink():
            try:
                dst.unlink()
            except Exception:
                pass
        dst.symlink_to(src.resolve())
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown move_mode: {mode}")


def _group_by_speaker(files: List[Path], get_speaker_id: Optional[Callable[[Path], Optional[str]]]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    if get_speaker_id is None:
        groups["__all__"] = list(files)
        return groups
    for f in files:
        sid = get_speaker_id(f)
        if sid is None:
            sid = "__unknown__"
        groups.setdefault(sid, []).append(f)
    return groups


def build_split(
    files: List[Path],
    impl: str,
    mode: str,
    value: float | int,
    seed: int,
    get_speaker_id: Optional[Callable[[Path], Optional[str]]] = None,
    custom_splitter: Optional[Callable[[List[Path], Dict], Tuple[List[Path], List[Path]]]] = None,
    split_params: Optional[Dict] = None,
) -> Tuple[List[Path], List[Path]]:
    """
    Returns (train_files, dev_files)
    impl: random_file | random_speaker | custom
    mode: ratio | sample_count | speaker_count
    value: if ratio -> 0..1; if counts -> int
    """
    if impl == "custom":
        if custom_splitter is None:
            raise NotImplementedError("Custom splitter requested but not provided")
        return custom_splitter(files, split_params or {})

    rng = random.Random(seed)

    if impl == "random_file":
        shuffled = list(files)
        rng.shuffle(shuffled)
        if mode == "ratio":
            assert 0.0 < float(value) < 1.0, "ratio must be (0,1)"
            k = int(round(len(shuffled) * float(value)))
            return shuffled[:k], shuffled[k:]
        elif mode == "sample_count":
            k = max(0, min(int(value), len(shuffled)))
            return shuffled[:k], shuffled[k:]
        else:
            k = int(round(len(shuffled) * 0.95))
            return shuffled[:k], shuffled[k:]

    elif impl == "random_speaker":
        groups = _group_by_speaker(files, get_speaker_id)
        speakers = list(groups.keys())
        rng.shuffle(speakers)
        if mode == "ratio":
            k = int(round(len(speakers) * float(value)))
            train_spk = set(speakers[:k])
        elif mode == "speaker_count":
            k = max(1, min(int(value), len(speakers)))
            train_spk = set(speakers[:k])
        else:  # sample_count
            target = int(value)
            total = 0
            train_spk = set()
            for s in speakers:
                train_spk.add(s)
                total += len(groups[s])
                if total >= target:
                    break
        train_files: List[Path] = []
        dev_files: List[Path] = []
        for s, fl in groups.items():
            (train_files if s in train_spk else dev_files).extend(fl)
        return train_files, dev_files

    else:
        raise ValueError(f"Unknown split impl: {impl}")


def ensure_wavs_tree(
    raw_dir: Path,
    train_subdir: str,
    dev_subdir: str,
    move_mode: str,
    split_cfg: Dict,
    get_speaker_id: Optional[Callable[[Path], Optional[str]]] = None,
    custom_splitter: Optional[Callable[[List[Path], Dict], Tuple[List[Path], List[Path]]]] = None,
) -> Tuple[Path, Path]:
    """
    Ensure raw_dir has wavs/train and wavs/dev. Returns (train_dir, dev_dir).
    If missing, build from all audio files under raw_dir, using split_cfg.
    Preserve only filenames in the created split to keep it simple.
    """
    train_dir = raw_dir / train_subdir
    dev_dir = raw_dir / dev_subdir

    if train_dir.exists() and dev_dir.exists():
        return train_dir, dev_dir

    all_files = [p for p in discover_audio_files(raw_dir) if p.is_file()]
    ensure_dir(train_dir)
    ensure_dir(dev_dir)
    if not all_files:
        return train_dir, dev_dir

    impl = split_cfg.get("impl", "random_file")
    mode = split_cfg.get("mode", "ratio")
    value = split_cfg.get("value", 0.95)
    seed = int(split_cfg.get("seed", 42))
    params = split_cfg.get("params", {})

    train_files, dev_files = build_split(
        all_files, impl, mode, value, seed, get_speaker_id, custom_splitter, params
    )

    for src in train_files:
        dst = train_dir / src.name
        _symlink_or_copy(src, dst, move_mode)
    for src in dev_files:
        dst = dev_dir / src.name
        _symlink_or_copy(src, dst, move_mode)

    return train_dir, dev_dir


def _list_audio(d: Path) -> List[Path]:
    files: List[Path] = []
    if not d.exists():
        return files
    for ext in SUPPORTED_EXTS:
        files.extend(d.rglob(f"*{ext}"))
    return files


def select_split_files(
    raw_dir: Path,
    train_subdir: str,
    dev_subdir: str,
    split_cfg: Dict,
    get_speaker_id: Optional[Callable[[Path], Optional[str]]] = None,
    custom_splitter: Optional[Callable[[List[Path], Dict], Tuple[List[Path], List[Path]]]] = None,
) -> Tuple[List[Path], List[Path]]:
    """
    Determine which files belong to train and dev without materialising anything in raw_dir.

    Policy:
      - If BOTH raw_dir/{train_subdir,dev_subdir} exist AND contain audio, return those files as-is.
      - Otherwise, treat ALL audio files under raw_dir (including any inside those subdirs) as the pool
        and split according to split_cfg. This avoids partial/inconsistent splits.
    """
    train_dir = raw_dir / train_subdir
    dev_dir = raw_dir / dev_subdir

    train_existing = _list_audio(train_dir)
    dev_existing = _list_audio(dev_dir)

    # Respect only when both populated
    if train_existing and dev_existing:
        return train_existing, dev_existing

    # Build pool from ALL audio under raw_dir (including any inside subdirs)
    pool = [p for p in discover_audio_files(raw_dir) if p.is_file()]
    if not pool:
        return [], []

    impl = split_cfg.get("impl", "random_file")
    mode = split_cfg.get("mode", "ratio")
    value = split_cfg.get("value", 0.95)
    seed = int(split_cfg.get("seed", 42))
    params = split_cfg.get("params", {})

    train_files, dev_files = build_split(
        pool, impl, mode, value, seed, get_speaker_id, custom_splitter, params
    )
    return train_files, dev_files


try:
    _is_under  # type: ignore[name-defined]
except NameError:  # pragma: no cover
    def _is_under(child: Path, parent: Path) -> bool:
        try:
            child.relative_to(parent)
            return True
        except Exception:
            return False
