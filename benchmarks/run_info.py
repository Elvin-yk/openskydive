"""Identify the checkout that supplied a local benchmark."""

import subprocess
from pathlib import Path


def revision() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parent, timeout=3,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}
