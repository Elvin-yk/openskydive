"""Run trusted fixture code in a child on a private, non-switchable Win32 desktop."""

import asyncio
import ctypes
import multiprocessing
import secrets
import sys
from ctypes import wintypes as w

from openskydive.backends.windows_uia import WindowsControls


# Create windows, enumerate and read/write our own objects. Deliberately
# omit the right to switch the visible desktop or install input hooks.
_RIGHTS = 0x00C7


def _api():
    ui = ctypes.WinDLL("user32", use_last_error=True)
    ui.CreateDesktopW.argtypes = [w.LPCWSTR, w.LPCWSTR, w.LPVOID, w.DWORD, w.DWORD, w.LPVOID]
    ui.CreateDesktopW.restype = w.HANDLE
    ui.OpenDesktopW.argtypes = [w.LPCWSTR, w.DWORD, w.BOOL, w.DWORD]
    ui.OpenDesktopW.restype = w.HANDLE
    ui.SetThreadDesktop.argtypes = [w.HANDLE]
    ui.CloseDesktop.argtypes = [w.HANDLE]
    return ui


def attach(desktop):
    if not _api().SetThreadDesktop(desktop):
        raise ctypes.WinError(ctypes.get_last_error())


class FixtureReader(WindowsControls):
    def _work(self, com):
        attach(self.desktop)
        super()._work(com)


def _child(name, check, args):
    # Run COM in a child. Its helper windows can outlive CoUninitialize
    # and keep the desktop handle busy until the child exits.
    desktop = _api().OpenDesktopW(name, 0, False, _RIGHTS)
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    attach(desktop)
    asyncio.run(check(desktop, *args))


def run_isolated(check, *args, timeout=30):
    if sys.platform != "win32":
        raise SystemExit("This check requires Windows.")
    if not __debug__:
        raise SystemExit("Run without -O so every native invariant is checked.")
    name = "OpenSkydiveTest-" + secrets.token_hex(16)
    ui = _api()
    desktop = ui.CreateDesktopW(name, None, None, 0, _RIGHTS, None)
    if not desktop:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        worker = multiprocessing.get_context("spawn").Process(target=_child, args=(name, check, args))
        worker.start()
        try:
            worker.join(timeout=timeout)
            if worker.is_alive():
                raise TimeoutError("Isolated Windows check timed out")
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        if worker.exitcode != 0:
            raise RuntimeError("Isolated Windows check failed")
    finally:
        if not ui.CloseDesktop(desktop):
            raise ctypes.WinError(ctypes.get_last_error())
