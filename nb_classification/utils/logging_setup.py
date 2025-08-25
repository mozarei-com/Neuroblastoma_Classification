from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

_PathLike = Union[str, Path]

_CONFIGURED = False  # ensure idempotency


def _project_root() -> Path:
    """Resolve project root assuming this file lives at:
    <root>/nb_classification/utils/logger.py
    """
    return Path(__file__).resolve().parents[2]


def _ensure_dir(p: Path) -> None:
    """Create directory if missing; raise with context on failure."""
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise FileNotFoundError(f"Failed to create directory '{p}': {e}") from e


def add_logger(
    log_dir: Optional[_PathLike] = None,
    add_file_handler: bool = False,
    level: int = logging.INFO,
    file_level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,
    backups: int = 3,
) -> logging.Logger:
    """
    Configure and return the package logger 'nb_classification'.
    Idempotent: repeated calls won't duplicate handlers.

    - log_dir: custom directory (default: <root>/data/logs)
    - add_file_handler: also log to a rotating file
    - level: logger + stream handler level
    - file_level: file handler level
    - max_bytes/backups: rotate file when size exceeds max_bytes
    """
    global _CONFIGURED
    logger = logging.getLogger("nb_classification")
    logger.setLevel(level)

    # Build target paths if file logging enabled
    log_file: Optional[Path] = None
    if add_file_handler:
        root = _project_root()
        logs_path = Path(log_dir) if log_dir else (root / "data" / "logs")
        _ensure_dir(logs_path)
        log_file = logs_path / "events.log"

    fmt = "%(asctime)s %(levelname)s %(name)s %(module)s:%(lineno)d - %(message)s"
    formatter = logging.Formatter(fmt)

    # Always add stream handler once
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setLevel(level)
        sh.setFormatter(formatter)
        logger.addHandler(sh)

    # Optional rotating file handler
    if log_file:
        need_file = True
        for h in logger.handlers:
            if isinstance(h, (RotatingFileHandler, logging.FileHandler)):
                if getattr(h, "baseFilename", None) == str(log_file):
                    need_file = False
                    break
        if need_file:
            fh = RotatingFileHandler(str(log_file), maxBytes=max_bytes, backupCount=backups)
            fh.setLevel(file_level)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    _CONFIGURED = True
    return logger


def get_logger() -> logging.Logger:
    """Convenience accessor that ensures default configuration once."""
    return add_logger(add_file_handler=False)
