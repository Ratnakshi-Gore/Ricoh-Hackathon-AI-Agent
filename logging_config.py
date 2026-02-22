"""
logging_config.py — Centralized logging for the Ricoh RAG system.

All modules import get_logger(__name__) to write to the shared log file.
Log file: logs/app.log (rotated at 5 MB, 3 backups).
"""
import logging
import os
from logging.handlers import RotatingFileHandler

LOGS_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, "app.log")

_FORMATTER = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Track loggers we've already configured
_configured: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger writing to logs/app.log (rotating file only).
    No console/stderr output — Streamlit captures stderr and shows it in the UI.
    Safe to call multiple times for the same name.
    """
    logger = logging.getLogger(name)

    if name in _configured:
        return logger

    _configured.add(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # don't double-log via root

    # Rotating file handler — DEBUG and above
    fh = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_FORMATTER)
    logger.addHandler(fh)

    return logger
