"""Check the actual child lifecycle without loading application or model code."""

import os
import signal
import subprocess
from unittest.mock import Mock, call, patch

import pytest

from scripts.watch_tests import _stop_group, watch


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX test process groups")


@pytest.mark.parametrize("exit_at", ["before", "term", "kill", "raced", "denied"])
def test_stop_only_escalates_a_live_worker(exit_at):
    child = Mock(pid=1234)
    child.poll.side_effect = [0 if exit_at == "before" else None, 1 if exit_at == "raced" else None]
    if exit_at == "kill":
        child.wait.side_effect = [subprocess.TimeoutExpired("pytest", .3), -9]
    with patch("scripts.watch_tests.os.killpg") as send:
        if exit_at in {"raced", "denied"}:
            send.side_effect = PermissionError()
        if exit_at == "denied":
            with pytest.raises(PermissionError):
                _stop_group(child, .3)
        else:
            _stop_group(child, .3)
        expected = [] if exit_at == "before" else [call(child.pid, signal.SIGTERM)]
        if exit_at == "kill":
            expected.append(call(child.pid, signal.SIGKILL))
        assert send.call_args_list == expected


@pytest.fixture
def worker(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    target = tmp_path / "test_worker.py"
    # Avoid inheriting plugins or a parent's external test configuration.
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")

    def run(source, *, silence=15):
        target.write_text(source, encoding="utf-8")
        code = watch(["-m", "pytest", "-vv", "-c", str(config), str(target)],
                     silence=silence, grace=.3, tick=.05)
        return code, capfd.readouterr().out

    return run


@pytest.mark.parametrize("success", [True, False])
def test_observer_preserves_exit_code_output_and_one_attempt(worker, success):
    code, log = worker(f"def test_probe():\n    assert {success}\n")
    assert code == int(not success)
    assert log.count("::test_probe " + ("PASSED" if success else "FAILED")) == 1
    assert "No pytest output" not in log


def test_observer_reports_a_thread_blocking_interpreter_shutdown(worker, tmp_path):
    marker = tmp_path / "started"
    code, log = worker(
        "import signal, threading, time\n"
        "from pathlib import Path\n"
        "def stuck_in_shutdown():\n"
        "    time.sleep(45)\n"
        "def test_exit():\n"
        f"    Path({str(marker)!r}).touch()\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    threading.Thread(target=stuck_in_shutdown, daemon=False).start()\n",
        silence=4,
    )
    assert code == 124 and marker.is_file()
    assert "::test_exit PASSED" in log and "No pytest output" in log
    assert "stuck_in_shutdown" in log


def test_observer_reports_a_stall_outside_the_pytest_case_timeout(worker):
    code, log = worker(
        "import time\n"
        "def stuck_collecting():\n"
        "    time.sleep(45)\n"
        "stuck_collecting()\n",
        silence=4,
    )
    assert code == 124 and "No pytest output" in log
    assert "stuck_collecting" in log
