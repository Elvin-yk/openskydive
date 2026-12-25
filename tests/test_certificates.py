"""HTTPS must work with a Python that has no certificate roots, without turning verification off."""

import asyncio
import os
import ssl
import subprocess
import sys
from types import SimpleNamespace

import aiohttp
import pytest

from openskydive import certificates
from openskydive.config import Settings
from openskydive.providers.catalog import probe_provider
from openskydive.providers.check import try_model

STARTUP = """
import sys
from openskydive.cli import main
assert "aiohttp" not in sys.modules
try:
    main(["--version"])
except SystemExit:
    pass
import ssl
context = ssl.create_default_context()
print(context.cert_store_stats()["x509_ca"] > 0, context.verify_mode.name)
"""


def _setup(monkeypatch, *, platform="darwin", cafile=None, exists=True, **env):
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.setenv(name, "")  # Records the original value even when it was unset.
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(certificates, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(certificates.ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=cafile, capath=None))
    monkeypatch.setattr(certificates.os.path, "exists", lambda path: exists)
    certificates.use_system_roots()
    return certificates.os.environ.get("SSL_CERT_FILE")


def test_macos_python_without_roots_uses_the_system_list(monkeypatch):
    assert _setup(monkeypatch) == certificates.MACOS_ROOTS


@pytest.mark.parametrize("case, expected", [
    ({"platform": "linux"}, None), ({"platform": "win32"}, None), ({"cafile": "/own/cert.pem"}, None),
    ({"exists": False}, None), ({"SSL_CERT_FILE": "/company.pem"}, "/company.pem"), ({"SSL_CERT_DIR": "/company"}, None),
])
def test_existing_roots_and_other_systems_are_left_alone(monkeypatch, case, expected):
    assert _setup(monkeypatch, **case) == expected


@pytest.mark.skipif(sys.platform != "darwin", reason="python.org builds lack roots only on macOS")
def test_the_client_has_roots_before_aiohttp_reads_them():
    env = {name: value for name, value in os.environ.items() if name not in {"SSL_CERT_FILE", "SSL_CERT_DIR"}}
    out = subprocess.run([sys.executable, "-c", STARTUP], capture_output=True, text=True, check=True, env=env).stdout
    assert out.split()[-2:] == ["True", "CERT_REQUIRED"]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_an_untrusted_certificate_is_reported_as_such(monkeypatch, provider):
    async def refuse(self, *args, **kwargs):
        raise aiohttp.ClientConnectorCertificateError(
            SimpleNamespace(host="models.example.com", port=443, is_ssl=True), ssl.SSLCertVerificationError("secret-key"))

    monkeypatch.setattr(aiohttp.ClientSession, "_request", refuse)
    url = "https://models.example.com/v1"
    listed = asyncio.run(probe_provider(provider=provider, base_url=url, api_key="secret-key"))
    tried = asyncio.run(try_model(Settings(provider=provider, base_url=url, api_key="secret-key", model="m")))
    assert (listed["ok"], listed["reason"], tried["ok"], tried["reason"]) == (False, "certificate", False, "certificate")
    assert "secret-key" not in str(listed) + str(tried)
