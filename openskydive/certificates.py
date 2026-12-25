"""Give Python the certificate roots it needs to verify HTTPS services."""

from __future__ import annotations

import os
import ssl
import sys

MACOS_ROOTS = "/etc/ssl/cert.pem"


def use_system_roots() -> None:
    """Python from python.org has no roots on macOS until the user runs a separate command.

    Every HTTPS request then fails. Point OpenSSL at the list that macOS ships.
    Verification stays on, and any roots the user or Python already has win.
    """
    if sys.platform != "darwin" or os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return
    paths = ssl.get_default_verify_paths()
    if not paths.cafile and not paths.capath and os.path.exists(MACOS_ROOTS):
        os.environ["SSL_CERT_FILE"] = MACOS_ROOTS
