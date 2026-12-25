"""A small local log that explains failed connections and tasks."""

from __future__ import annotations

import logging
import os
import platform
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__

LOG_FILE = Path("logs") / "openskydive.log"

# Providers often repeat part of a key in their error text.
_SECRET = re.compile(
    r"\bBearer\s+\S+"
    r"|\b(?:sk|rk|pk|gsk|xai)-[\w-]{6,}"
    r"|\bAIza[\w-]{10,}"
    r"|[*\u2022]{2,}[\w-]*"
    r"|\b(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{32,}",
    re.ASCII | re.IGNORECASE,
)


def redact(text: object, limit: int = 300) -> str:
    """One short line without anything that looks like a credential."""
    line = _SECRET.sub("***", " ".join(str(text).split()))
    return line if len(line) <= limit else line[:limit] + "…"


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return _SECRET.sub("***", super().format(record))


class _PrivateFile(RotatingFileHandler):
    def _open(self):  # Also runs after each rotation.
        return open(self.baseFilename, self.mode, encoding=self.encoding, errors="replace",
                    opener=lambda path, flags: os.open(path, flags, 0o600))


def start_log(home: Path) -> Path | None:
    """Write to the terminal and to at most three 1 MB files under ``home``."""
    root = logging.getLogger("openskydive")
    path = home / LOG_FILE
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(_PrivateFile(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8"))
    except OSError as exc:
        print(f"Could not open the log file: {exc}", file=sys.stderr)
        path = None
    for old in list(root.handlers):
        root.removeHandler(old)
        old.close()
    for handler in handlers:
        handler.setFormatter(_Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.info("Started OpenSkydive %s on %s with Python %s", __version__, platform.platform(terse=True),
              platform.python_version())
    return path
