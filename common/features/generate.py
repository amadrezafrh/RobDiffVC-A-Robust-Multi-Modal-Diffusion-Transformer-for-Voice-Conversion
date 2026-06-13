"""Generic feature generation core (framework-agnostic).

Provides a single entry point `run_feature_generation used by thin
Hydra wrappers (e.g. `mel.generation). Handles:
  * Dynamic registry loading (by feature *group*)
  * Parallel extraction with a single global tqdm progress bar
  * Graceful error isolation (continues on per‑file failure)

Extend `_ensure_registry with additional groups (semantic, speaker, etc.).
"""
from __future__ import annotations
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import logging
import multiprocessing as mp
from hydra.utils import get_original_cwd
from typing import List, Tuple, Any
import copy
import torch  # add torch for device selection

from common.files import list_audio_files
from common.parallel import split_even
from common.features.registry import get_extractor_class
from common.features.dumper import FeatureDumper

logger = logging.getLogger(__name__)

# ---------------- Internal helpers -----------------

def _worker(files: List[str], cfg_dict: dict, impl: str, out_dir: str, idx: int, q: mp.Queue):
    """Worker process.

    Parameters
    ----------
    files : list[str]
        Shard of audio file paths.
    cfg_dict : dict
        Resolved feature configuration (serialisable form).
    impl : str
        Registry implementation key.
    out_dir : str
        Output directory (shared, created by parent).
    idx : int
        Process index for completion signalling.
    q : mp.Queue
        Queue used to report per‑file progress & final completion.
    """
    # Ensure registry is loaded in the spawned process
    try:
        grp = cfg_dict.get('feature_group', None) if isinstance(cfg_dict, dict) else None
        if grp:
            _ensure_registry(grp)
    except Exception:
        pass
    # Device selection (set before model init so 'cuda' maps to correct index)
    proc_dev = None
    try:
        proc_block = cfg_dict.get('processing', {}) if isinstance(cfg_dict, dict) else {}
        proc_dev = proc_block.get('device', None)
        if proc_dev is not None and torch.cuda.is_available():
            torch.cuda.set_device(int(proc_dev))
    except Exception:  # pragma: no cover
        pass

    cfg = OmegaConf.create(cfg_dict)
    cls = get_extractor_class(impl)
    extractor = cls(cfg)  # type: ignore[arg-type]
    if proc_dev is not None and torch.cuda.is_available():  # ensure extractor.device consistent
        try:
            extractor.to(torch.device('cuda'))  # current device already set
        except Exception:
            pass
    dumper = FeatureDumper(extractor, preserve_tree=True, base_dir=Path(cfg_dict.get('base_input_dir', '.')))  # type: ignore[arg-type]
    out_path = Path(out_dir)
    for wav in files:
        try:
            dumper.dump([wav], out_path, show_progress=False)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Worker {idx} failed: {wav} :: {e.__class__.__name__}: {e}")
        finally:
            # Always push progress so global bar advances even on failure
            try:
                q.put(("file", 1))
            except Exception:  # pragma: no cover
                pass
    try:
        q.put(("proc_done", idx))
    except Exception:  # pragma: no cover
        pass

def _ensure_registry(group: str):
    """Dynamically import modules so they register their extractors.

    Add future feature groups here (e.g. 'semantic').
    """
    if group == "mel":  # extend with semantic, speaker, prosody, etc.
        import mel.extractor  # noqa: F401
    elif group == "semantic":
        import semantic.extractor  # noqa: F401
    elif group == "timbre":
        import timbre.extractor


# ---------------- Public API -----------------

def run_feature_generation(config: DictConfig, group_override: str = "mel") -> None:
    """Run feature extraction for a given config *group*.

    Parameters
    ----------
    config : DictConfig
        Full Hydra config containing a block named after the group
        (e.g. `mel) plus a dataset.processed_dir containing WAVs.
    group_override : str, default 'mel'
        Which feature group block to extract (mirrors registry key set).
    """
    group = group_override
    _ensure_registry(group)
    if not hasattr(config, group):  # Defensive: explicit failure vs. silent skip
        raise KeyError(f"Config missing group '{group}' block")

    feat_cfg = getattr(config, group)
    if "type" not in feat_cfg or "name" not in feat_cfg:
        raise KeyError(f"{group}.type and {group}.name are required")
    # original working directory (Hydra) for resolving relative weight paths
    from hydra.utils import get_original_cwd as _goc
    _orig_cwd = _goc()
    impl = feat_cfg.type
    output_tag = feat_cfg.name
    # Validate extractor implementation early (before spawning workers)
    from common.features.registry import list_extractors as _list_ex
    available_impls = _list_ex()
    if impl not in available_impls:
        raise ValueError(
            f"Unknown extractor type '{impl}'. Available: {available_impls}. Check for typos."
        )

    # Resolve dataset path relative to original Hydra CWD
    base_dir_raw = Path(config.dataset.processed_dir)
    base_dir = base_dir_raw if base_dir_raw.is_absolute() else Path(get_original_cwd()) / base_dir_raw
    wavs_dir = base_dir / "wavs"
    input_dir = wavs_dir if wavs_dir.exists() else base_dir
    output_dir = base_dir / output_tag

    logger.info(f"[Feature] group={group} name={output_tag} type={impl}")
    logger.info(f"Base directory:  {base_dir}")
    logger.info(f"Input directory:  {input_dir}")
    logger.info(f"Output directory: {output_dir}")

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_files = list_audio_files(input_dir)
    if not audio_files:
        logger.warning("No audio files found; nothing to do.")
        return
    logger.info(f"Discovered {len(audio_files)} audio files")

    proc_cfg = getattr(feat_cfg, "processing", None)
    n_process_req = int(getattr(proc_cfg, "n_process", 1)) if proc_cfg is not None else 1
    if n_process_req < 1:
        n_process_req = 1
    devices = []
    if proc_cfg is not None and hasattr(proc_cfg, "devices"):
        try:
            devices = list(proc_cfg.devices)  # type: ignore[attr-defined]
        except Exception:
            devices = []
    # Interpretation: n_process_req = processes per device
    if devices:
        total_processes = n_process_req * len(devices)
        logger.info(f"Configured devices={devices} processes_per_device={n_process_req} total_processes={total_processes}")
    else:
        total_processes = n_process_req
        logger.info(f"Configured processes={total_processes} (no explicit devices list)")

    if total_processes > 1 and len(audio_files) > 1:
        logger.info(f"Parallel extraction: total_processes={total_processes}")
        cfg_dict = OmegaConf.to_container(feat_cfg, resolve=True)  # serialisable dict
        if isinstance(cfg_dict, dict):  # inject without mutating structured node
            cfg_dict.setdefault("original_cwd", _orig_cwd)
            cfg_dict.setdefault("base_input_dir", str(input_dir))
            cfg_dict.setdefault("feature_group", group)
        shards = split_even(audio_files, total_processes)
        ctx = mp.get_context("spawn")
        q: mp.Queue[Tuple[str, Any]] = ctx.Queue()
        procs: list[mp.Process] = []
        for idx, shard in enumerate(shards):
            cfg_proc = copy.deepcopy(cfg_dict)
            if devices:
                dev_assigned = devices[idx // n_process_req]
                if isinstance(cfg_proc, dict):
                    proc_block = cfg_proc.get('processing') or {}
                    proc_block['device'] = dev_assigned
                    cfg_proc['processing'] = proc_block
            p = ctx.Process(target=_worker, args=(shard, cfg_proc, impl, str(output_dir), idx, q))
            p.start()
            procs.append(p)
        total = len(audio_files)
        done_files = 0
        finished = set()
        from tqdm import tqdm
        with tqdm(total=total, desc=group, leave=True) as bar:
            while done_files < total:
                kind, value = q.get()
                if kind == "file":
                    done_files += value
                    bar.update(value)
                elif kind == "proc_done":
                    finished.add(value)
                    bar.set_postfix(proc=f"{len(finished)}/{len(procs)}")
        for p in procs:
            p.join()
        logger.info(f"All processes finished ({len(finished)}/{len(procs)})")
    else:
        cls = get_extractor_class(impl)
        if cls is None:
            raise ValueError(f"Unknown extractor type: {impl}")
        feat_cfg_local = OmegaConf.merge(OmegaConf.create({"original_cwd": _orig_cwd}), feat_cfg)
        extractor = cls(feat_cfg_local)  # type: ignore[arg-type]
        # Single-process device assignment
        try:
            devs = getattr(feat_cfg.processing, 'devices', [])  # type: ignore[attr-defined]
            if devs and torch.cuda.is_available():
                torch.cuda.set_device(int(devs[0]))
                extractor.to(torch.device('cuda'))
        except Exception:
            pass
        from common.features.dumper import FeatureDumper as _FD
        _FD(extractor, preserve_tree=True, base_dir=input_dir).dump(audio_files, output_dir)

    logger.info(f"Extraction complete → {output_dir}")

__all__ = ["run_feature_generation"]