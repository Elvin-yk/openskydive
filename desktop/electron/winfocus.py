"""Check Windows focus and approval shortcut release without generating input."""

import ctypes
import json
import sys
import time
from ctypes import wintypes

u = ctypes.windll.user32
k = ctypes.windll.kernel32
u.GetForegroundWindow.restype = wintypes.HWND
u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
u.GetWindowThreadProcessId.restype = wintypes.DWORD
u.IsWindowVisible.argtypes = [wintypes.HWND]
u.IsWindowVisible.restype = wintypes.BOOL
u.IsIconic.argtypes = [wintypes.HWND]
u.IsIconic.restype = wintypes.BOOL
u.SetForegroundWindow.argtypes = [wintypes.HWND]
u.SetForegroundWindow.restype = wintypes.BOOL
u.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
u.AttachThreadInput.restype = wintypes.BOOL
u.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u.GetClassNameW.restype = ctypes.c_int
u.GetAsyncKeyState.argtypes = [ctypes.c_int]
u.GetAsyncKeyState.restype = ctypes.c_short
k.GetCurrentThreadId.restype = wintypes.DWORD
SHELL_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW", "#32768"}
# Ctrl, Shift, Y, N, Alt, left Windows, right Windows.
APPROVAL_KEYS = (0x11, 0x10, ord("Y"), ord("N"), 0x12, 0x5B, 0x5C)


def released():
    """Wait briefly for the approval chord and modifiers to be up."""
    deadline = time.monotonic() + 1.0
    try:
        while time.monotonic() < deadline:
            if not any(u.GetAsyncKeyState(key) & 0x8000 for key in APPROVAL_KEYS):
                return True
            time.sleep(0.02)
    except (OSError, ctypes.ArgumentError):
        return False
    return False


def owner(hwnd):
    pid = wintypes.DWORD()
    thread = u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) if hwnd else 0
    return thread, pid.value


def external(hwnd, shell_pid):
    _, pid = owner(hwnd)
    if not pid or pid == shell_pid or not u.IsWindowVisible(hwnd) or u.IsIconic(hwnd):
        return None
    name = ctypes.create_unicode_buffer(256)
    if not u.GetClassNameW(hwnd, name, len(name)) or name.value in SHELL_CLASSES:
        return None
    return int(hwnd), pid


def restore(target, hud, shell_pid):
    """Allow one transition from our own foreground HUD, never from another app."""
    thread, pid = owner(hud)
    hwnd = target[0]
    if not thread or pid != shell_pid or external(hwnd, shell_pid) != target:
        return False
    current = k.GetCurrentThreadId()
    if u.GetForegroundWindow() != hud or not u.AttachThreadInput(current, thread, True):
        return False
    try:
        if (external(hwnd, shell_pid) != target or owner(hud) != (thread, shell_pid)
                or u.GetForegroundWindow() != hud):
            return False
        return bool(u.SetForegroundWindow(hwnd))
    finally:
        u.AttachThreadInput(current, thread, False)


def handoff(shell_pid, hud, target=None):
    if not shell_pid or not hud:
        return None
    activating = bool(target and u.GetForegroundWindow() == hud)
    if activating and not restore(target, hud, shell_pid):
        return None
    # Allow a briefly empty foreground during activation. Any positive
    # mismatch is final, even if the requested app later comes back.
    candidate = target
    consecutive = 0
    for _ in range(7):
        hwnd = u.GetForegroundWindow()
        if hwnd and not (activating and hwnd == hud):
            activating = False
            actual = external(hwnd, shell_pid)
            if not actual or (candidate and actual != candidate):
                return None
            candidate = actual
            consecutive += 1
            if consecutive == 2:
                return candidate if u.GetForegroundWindow() == hwnd else None
        else:
            consecutive = 0
        time.sleep(0.025)
    return None


def main(args):
    if args == ["released"]:
        print(json.dumps(released()))
        return
    if len(args) == 2 and args[0] == "active":
        result = external(u.GetForegroundWindow(), int(args[1]))
    elif len(args) in (3, 5) and args[0] == "handoff":
        target = (int(args[3]), int(args[4])) if len(args) == 5 else None
        result = handoff(int(args[1]), int(args[2]), target)
    else:
        raise SystemExit("usage: winfocus.py released | active <shell-pid> | handoff <shell-pid> <hud> [<hwnd> <pid>]")
    print(json.dumps({"hwnd": result[0], "pid": result[1]} if result else None))


if __name__ == "__main__":
    main(sys.argv[1:])
