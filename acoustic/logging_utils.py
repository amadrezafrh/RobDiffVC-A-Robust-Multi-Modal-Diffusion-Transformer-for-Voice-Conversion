from __future__ import annotations
import logging
from pathlib import Path


def setup_acoustic_logging(base_dir: Path, to_console: bool = True) -> logging.Logger:
    """
    Configure a module-level logger for the 'acoustic' namespace that writes to
    base_dir/run.log and optionally mirrors to console. Formatter is message-only
    so callers control exact line format (column-aligned, etc.).
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    log_path = base_dir / "run.log"

    logger = logging.getLogger("acoustic")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Message-only formatter; callers build aligned strings
    formatter = logging.Formatter(fmt="%(message)s")

    # File handler (idempotent)
    has_file = False
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler):
            try:
                if Path(getattr(h, 'baseFilename', '')).resolve() == log_path.resolve():
                    has_file = True
                    break
            except Exception:
                pass
    if not has_file:
        fh = logging.FileHandler(log_path, mode="a")
        fh.setFormatter(formatter)
        fh.setLevel(logging.INFO)
        logger.addHandler(fh)

    # Console handler (optional, idempotent)
    if to_console:
        has_console = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers)
        if not has_console:
            ch = logging.StreamHandler()
            ch.setFormatter(formatter)
            ch.setLevel(logging.INFO)
            logger.addHandler(ch)

    return logger