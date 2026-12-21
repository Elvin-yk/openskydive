"""Tiny Win32 foreground-window helper for the floating orb focus handoff."""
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
u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
u.ShowWindow.restype = wintypes.BOOL
u.BringWindowToTop.argtypes = [wintypes.HWND]
u.BringWindowToTop.restype = wintypes.BOOL
u.SetForegroundWindow.argtypes = [wintypes.HWND]
u.SetForegroundWindow.restype = wintypes.BOOL
u.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
u.AttachThreadInput.restype = wintypes.BOOL
u.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u.GetClassNameW.restype = ctypes.c_int
u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
u.GetWindowTextW.restype = ctypes.c_int


def info(hwnd):
    if not hwnd:
        return None
    cls = ctypes.create_unicode_buffer(256)
    title = ctypes.create_unicode_buffer(512)
    u.GetClassNameW(hwnd, cls, 256)
    u.GetWindowTextW(hwnd, title, 512)
    return {
        "hwnd": int(hwnd),
        "class": cls.value,
        "title": title.value,
        "visible": bool(u.IsWindowVisible(hwnd)),
        "iconic": bool(u.IsIconic(hwnd)),
    }


def active():
    return info(u.GetForegroundWindow())


def focus(hwnd):
    if not hwnd:
        return False
    cur_tid = k.GetCurrentThreadId()
    fg = u.GetForegroundWindow()
    fg_tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
    tgt_pid = wintypes.DWORD()
    tgt_tid = u.GetWindowThreadProcessId(hwnd, ctypes.byref(tgt_pid))
    if not tgt_tid or not tgt_pid.value:
        return False
    a1 = bool(fg_tid and fg_tid != cur_tid and u.AttachThreadInput(cur_tid, fg_tid, True))
    a2 = bool(tgt_tid != cur_tid and u.AttachThreadInput(cur_tid, tgt_tid, True))
    try:
        if u.IsIconic(hwnd):
            u.ShowWindow(hwnd, 9)  # SW_RESTORE
        elif not u.IsWindowVisible(hwnd):
            u.ShowWindow(hwnd, 5)  # SW_SHOW (only if actually hidden)
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
        time.sleep(0.03)
    finally:
        if a2:
            u.AttachThreadInput(cur_tid, tgt_tid, False)
        if a1:
            u.AttachThreadInput(cur_tid, fg_tid, False)
    return int(u.GetForegroundWindow() or 0) == int(hwnd)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "active"
    if cmd == "active":
        print(json.dumps(active()))
    elif cmd == "focus" and len(sys.argv) > 2:
        ok = focus(int(sys.argv[2]))
        print(json.dumps({"ok": ok, "active": active()}))
    else:
        raise SystemExit("usage: winfocus.py active | focus <hwnd>")
