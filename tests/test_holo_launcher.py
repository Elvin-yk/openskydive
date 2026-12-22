"""Exercise the Ubuntu launcher argument boundary without a GPU, server or real lock."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def bash_command():
    if sys.platform != "win32":
        return shutil.which("bash")
    # Never launch WSL in a test. Use only Git Bash on Windows.
    git = shutil.which("git")
    if git:
        exe = Path(git).parents[1] / "bin" / "bash.exe"
        if exe.is_file():
            return str(exe)
    return None


@pytest.mark.parametrize("count", [None, "1", "2", "4", "3", "1 --host 0.0.0.0"])
def test_local_scheduler_args(tmp_path, count):
    bash = bash_command()
    if not bash:
        pytest.skip("Requires Bash or Git for Windows")
    source = Path(__file__).parents[1] / "examples" / "serve_holo.sh"
    launcher = tmp_path / "launcher.sh"
    launcher.write_text(
        'export HOME="$PWD"\nflock() { return 0; }\n' + source.read_text(encoding="utf-8"),
        encoding="utf-8", newline="\n",
    )
    stub = tmp_path / "stub"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8", newline="\n")
    stub.chmod(0o700)
    for filename in ("config.json", "chat_template.jinja"):
        (tmp_path / filename).touch()
    env = {**os.environ, "VLLM_BIN": "./stub"}
    env.pop("HOLO_VLLM_SEQUENCES", None)
    if count is not None:
        env["HOLO_VLLM_SEQUENCES"] = count
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "launcher.sh", "vllm", "."], env=env,
        cwd=tmp_path, timeout=10, text=True, capture_output=True,
    )
    if count not in (None, "1", "2", "4"):
        assert result.returncode == 2 and not result.stdout
        assert not (tmp_path / ".cache").exists()
        return
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[:2] == ["serve", "."]
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--max-num-seqs") + 1] == (count or "1")
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.67"
    graph = json.loads(args[args.index("--compilation-config") + 1])
    assert graph["cudagraph_capture_sizes"] == [n for n in (1, 2, 4) if n <= int(count or "1")]
