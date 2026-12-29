"""Check installation and rollback against the shipped baseline in a disposable profile."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from . import release
else:
    import release


BASELINE = "522bb2af998b8b4f79ad8883d92f8b3f8d4d28e8"  # v0.1.0
REFERENCE = "OpenSkydive-0.1.0-windows-x64.zip"
REFERENCE_SHA256 = "124b0e63b19f2af43924ad3f28f817fe72901313244da1295dd185484555751c"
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


def create_profile(env: dict[str, str]):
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

    return check_profile


def probe(work: Path, env: dict[str, str], python: Path, prefix: Path) -> tuple[Path, str]:
    safe = {k: v for k, v in FIXTURE.items() if k != "gateway_token"}
    info = json.loads(subprocess.check_output(
        [python, "-I", "-c", PROBE, json.dumps(list(safe))], cwd=work, env=env, timeout=60,
    ))
    package = Path(info["package"]).resolve()
    if (not package.is_relative_to(prefix.resolve()) or Path(info["prefix"]).resolve() != prefix.resolve()
            or Path(info["home"]).resolve() != Path(env["OPENSKYDIVE_HOME"]).resolve() or info["settings"] != safe):
        raise ValueError("Installed code did not use the isolated installation and profile")
    return package, info["version"]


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
    check_profile = create_profile(env)
    for stage, wheel in (("baseline", previous), ("replacement", current), ("rollback", previous)):
        print(f"Testing {stage} with {wheel.name}", flush=True)
        options = ("--find-links", wheel.parent) if stage == "baseline" else (
            "--find-links", wheel.parent, "--force-reinstall",
        )
        release.run(*pip, "install", "--no-index", *options, wheel, env=env, cwd=work, timeout=180)
        release.run(*pip, "check", env=env, cwd=work, timeout=60)
        package, version = probe(work, env, python, venv)
        check_payload(wheel, package)
        # The reference build's scripted demo only knows photo annotations.
        # Verify installation in Guide without requesting an application edit.
        release.smoke_cli(work, [command], version, task="Point out the Photos icon")
        check_profile()

    release.run(*pip, "uninstall", "-y", "openskydive", env=env, cwd=work, timeout=60)
    release.run(python, "-I", "-c",
                "from importlib.util import find_spec; assert find_spec('openskydive') is None",
                env=env, cwd=work, timeout=30)
    if command.exists() or package.exists() or list(package.parent.glob("openskydive-*.dist-info")):
        raise ValueError("Uninstall left an executable, package or distribution metadata behind")
    check_profile()
    print("Verified installation, replacement, rollback, uninstall and profile preservation.")


def portable_baseline(work: Path) -> Path:
    cached = release.ROOT / "dist/v0.1.0" / REFERENCE
    if cached.is_file():
        if release.sha256(cached) != REFERENCE_SHA256:
            raise ValueError("Unexpected local reference ZIP digest")
        return cached
    url = "https://github.com/wr-web/openskydive/releases/download/v0.1.0/" + REFERENCE
    return release.download(url, REFERENCE_SHA256, work)


def installed_folder() -> Path | None:
    """Read the folder that the installer records for the current user."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\OpenSkydive") as key:
            return Path(winreg.QueryValueEx(key, "InstallFolder")[0])
    except FileNotFoundError:
        return None


def check_removed(paths: list[Path], log: Path) -> None:
    """Name everything that an uninstall left behind, with the folders Windows tried to remove."""
    left = [path for path in paths if path.exists()]
    if not left:
        return
    items = [str(item) for path in left for item in (path, *path.rglob("*"))]
    print(f"{len(items)} items left:", *items[:60], sep="\n  ")
    if log.is_file():
        lines = log.read_text(encoding="utf-16", errors="replace").splitlines()
        print(*[line for line in lines if re.search(r"FolderRemove|Note: 1: (?:19|23|29)", line)][-60:], sep="\n  ")
    raise ValueError(f"Uninstall left files or settings behind: {items[:3]}")


def installer(work: Path, candidate: Path) -> None:
    """Install and uninstall the MSI for this user, then reopen the original portable copy."""
    if installed_folder():
        raise ValueError("OpenSkydive is already installed for this user. Use a disposable Windows account")
    previous = portable_baseline(work)
    version, desktop = release.versions(release.ROOT, "")
    env = release.smoke_environment(work)
    check_profile = create_profile(env)
    menu = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs"
    shortcuts = [menu / "OpenSkydive.lnk", menu / "OpenSkydive Demo.lnk"]

    def start(folder: Path, files: dict[str, str], expected: str, ui_version: str) -> None:
        root = folder / "resources"
        python = root / "python/python.exe"
        # A version string alone cannot distinguish the two builds.
        changed = sorted(dict(files.items() - release.file_digests(folder).items()))
        if changed:
            raise ValueError(f"Application file mismatch: {changed[:8]}")
        package, actual = probe(work, env, python, python.parent)
        if (package != (root / "python/Lib/site-packages/openskydive").resolve() or actual != expected
                or release.read_json(root / "app/package.json")["version"] != ui_version):
            raise ValueError("Unexpected client or daemon")
        release.smoke_cli(work, [python, "-m", "openskydive"], actual, task="Point out the Photos icon")
        release.smoke_daemon(work, python, actual)
        check_profile()

    with tempfile.TemporaryDirectory(dir=work, prefix="reference ") as old:
        with zipfile.ZipFile(previous) as archive:
            archive.extractall(old)
        original = release.file_digests(Path(old))
        start(Path(old), original, "0.1.0", "0.1.0")
        with tempfile.TemporaryDirectory(dir=work, prefix="client \u6d4b\u8bd5 ") as folder:
            client = release.unpack_installer(candidate, Path(folder) / "msi")
            current = release.file_digests(client)
            start(client, current, version, desktop)

        release.msiexec("/i", candidate, work / "install.log")
        try:
            client = installed_folder()
            if client is None or not all(shortcut.is_file() for shortcut in shortcuts):
                raise ValueError("The installer did not register its folder and shortcuts")
            start(client, current, version, desktop)
            # Reading controls makes comtypes write interface modules next to the installed files.
            release.run(client / "resources/python/python.exe", "-c",
                        "from comtypes.client import GetModule; GetModule('UIAutomationCore.dll')",
                        cwd=work, env=env, timeout=60)
            added = [name for name in release.file_digests(client).keys() - current.keys()
                     if not name.startswith("resources/python/Lib/site-packages/comtypes/gen/")]
            if added:
                raise ValueError(f"The application wrote into its program folder: {sorted(added)[:8]}")
        finally:
            release.msiexec("/x", candidate, work / "uninstall.log")
        check_removed([client, *shortcuts], work / "uninstall.log")
        if installed_folder():
            raise ValueError("Uninstall left files or settings behind: registry")
        check_profile()
        start(Path(old), original, "0.1.0", "0.1.0")
    check_profile()
    print("Verified installation, uninstall, portable rollback and profile preservation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--baseline-repo", type=Path, default=release.ROOT,
                        help="Checkout containing the pinned baseline object when current history is shallow")
    source.add_argument("--installer", type=Path,
                        help="Install and uninstall a trusted local Windows x64 MSI for this user instead of wheels")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="openskydive-install-") as folder:
        if args.installer:
            if sys.platform != "win32" or not args.installer.is_file():
                parser.error("--installer requires Windows and a local MSI")
            installer(Path(folder), args.installer.resolve())
        else:
            exercise(Path(folder), args.baseline_repo.resolve())


if __name__ == "__main__":
    main()
