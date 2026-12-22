"""Test a committed wheel upgrade, rollback and uninstall in one disposable profile."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from . import release
else:
    import release


BASELINE = "522bb2af998b8b4f79ad8883d92f8b3f8d4d28e8"  # v0.1.0
SOURCES = ("openskydive", "LICENSE", "README.md", "pyproject.toml", "MANIFEST.in")
FIXTURE = {
    "provider": "mock", "voice_input": "off", "record_trajectory": False, "policy": "guide",
    "takeover_guard": True, "focus_guard": True, "windows_uia_actions": False,
    "memory_enabled": False, "share_controls": False, "gateway_token": "local-test-only",
}

# Execute in isolated mode with the installed interpreter, outside the repository.
PROBE = """
import json
from pathlib import Path
import sys
import openskydive
from openskydive.config import default_home, load_settings
cfg = load_settings()
public = cfg.public_dict()
assert cfg.gateway_token and cfg.gateway_token not in json.dumps(public)
assert public["has_gateway_token"] and not public["gateway_token"]
assert not cfg.controls_shared
print(json.dumps({
    "package": str(Path(openskydive.__file__).resolve().parent),
    "prefix": sys.prefix, "home": str(default_home()), "version": openskydive.__version__,
    "settings": {k: public[k] for k in json.loads(sys.argv[1])}
}))
"""


def build_wheel(work: Path, repo: Path, ref: str, env: dict[str, str]) -> Path:
    """Build from tracked sources only. Keep dependencies outside the test environment."""
    work.mkdir()
    source, archive, packages = work / "source", work / "source.zip", work / "packages"
    release.run("git", "archive", "--format=zip", "-o", archive, ref, "--", *SOURCES, cwd=repo, timeout=60)
    with zipfile.ZipFile(archive) as files:
        files.extractall(source)
    release.run(sys.executable, "-m", "pip", "wheel", "--disable-pip-version-check", "--only-binary=:all:",
                "--wheel-dir", packages, source, cwd=work, env=env, timeout=300)
    [wheel] = packages.glob("openskydive-*.whl")
    return wheel


def check_payload(wheel: Path, package: Path) -> None:
    with zipfile.ZipFile(wheel) as files:
        expected = {p: files.read(p) for p in files.namelist()
                    if p.startswith("openskydive/") and not p.endswith("/")}
    observed = {
        p.relative_to(package.parent).as_posix(): p.read_bytes()
        for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    }
    if "openskydive/__init__.py" not in expected or expected != observed:
        changed = sorted(k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k))
        raise ValueError(f"Installed package differs from the selected wheel: {changed[:8]}")


def exercise(work: Path, baseline_repo: Path) -> None:
    env = release.smoke_environment(work)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    for key in ("PIP_TARGET", "PIP_USER", "PIP_PREFIX", "VIRTUAL_ENV"):
        env.pop(key, None)
    previous = build_wheel(work / "previous", baseline_repo, BASELINE, env)
    current = build_wheel(work / "current", release.ROOT, "HEAD", env)
    venv = work / "client runtime"
    release.run(sys.executable, "-m", "venv", venv, cwd=work, env=env, timeout=120)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    command = scripts / ("openskydive.exe" if os.name == "nt" else "openskydive")
    pip = (python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check")
    profile = Path(env["OPENSKYDIVE_HOME"])
    profile.mkdir()
    config = profile / "config.json"
    original = json.dumps(FIXTURE, indent=2).encode()
    config.write_bytes(original)
    marker = profile / "saved-session.txt"
    marker.write_text("preserve", encoding="utf-8")

    def check_profile() -> None:
        if (config.read_bytes() != original or marker.read_text("utf-8") != "preserve"
                or (profile / "recordings").exists()):
            raise ValueError("Installation modified the saved preferences, local data or recording consent")

    safe = {k: v for k, v in FIXTURE.items() if k != "gateway_token"}
    for stage, wheel in (("baseline", previous), ("replacement", current), ("rollback", previous)):
        print(f"Testing {stage} with {wheel.name}", flush=True)
        options = ("--find-links", wheel.parent) if stage == "baseline" else ("--no-deps", "--force-reinstall")
        release.run(*pip, "install", "--no-index", *options, wheel, env=env, cwd=work, timeout=120)
        release.run(*pip, "check", env=env, cwd=work, timeout=60)
        info = json.loads(subprocess.check_output(
            [python, "-I", "-c", PROBE, json.dumps(list(safe))], cwd=work, env=env, timeout=60,
        ))
        package = Path(info["package"])
        if (not package.is_relative_to(venv.resolve()) or Path(info["prefix"]).resolve() != venv.resolve()
                or Path(info["home"]).resolve() != profile.resolve() or info["settings"] != safe):
            raise ValueError("Installed code did not use the isolated installation and profile")
        check_payload(wheel, package)
        # The reference build's scripted demo only knows photo annotations.
        # Verify installation in Guide without requesting an application edit.
        release.smoke_cli(work, [command], info["version"], task="Point out the Photos icon")
        check_profile()

    release.run(*pip, "uninstall", "-y", "openskydive", env=env, cwd=work, timeout=60)
    release.run(python, "-I", "-c",
                "from importlib.util import find_spec; assert find_spec('openskydive') is None",
                env=env, cwd=work, timeout=30)
    if command.exists() or package.exists() or list(package.parent.glob("openskydive-*.dist-info")):
        raise ValueError("Uninstall left an executable, package or distribution metadata behind")
    check_profile()
    print("Verified installation, replacement, rollback, uninstall and profile preservation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-repo", type=Path, default=release.ROOT,
                        help="Checkout containing the pinned baseline object when current history is shallow")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="openskydive-install-") as folder:
        exercise(Path(folder), args.baseline_repo.resolve())


if __name__ == "__main__":
    main()
