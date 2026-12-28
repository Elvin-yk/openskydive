"""Monitor-only Windows Graphics Capture with native per-session exclusions.

The ABI below follows Windows.Foundation.UniversalApiContract v19. Keep a
D3D device and staging texture, but no live session or queued frames between
observations. Only imported on Windows.
"""

from __future__ import annotations

import ctypes as ct
import time
from contextlib import ExitStack, contextmanager
from ctypes import POINTER, byref, c_int32, c_uint32, c_uint64, c_void_p

from comtypes import COMObject, GUID, HRESULT, IUnknown, STDMETHOD

from .windows_capture import CaptureUnavailable, ExclusionUnavailable
from .windows_display import Layout


_BGRA8 = 87  # DXGI_FORMAT_B8G8R8A8_UNORM
_ITEM = GUID("{79C3F95B-31F7-4EC2-A464-632EF5D30760}")
_DISPLAY_SESSION = GUID("{BB91F61B-218A-587D-8580-2701A74C0525}")
_SESSION7 = GUID("{82D1AA4D-4366-543E-A6D0-A4805E6BCF2C}")
_FRAME3 = GUID("{71616DC8-FEA5-5741-A3D8-591ACC39A9EE}")
_PTR = POINTER(c_void_p)


class _Inspectable(IUnknown):
    _iid_ = GUID("{AF86E2E0-B12D-4C6A-9C5A-D7AA65101E90}")
    _methods_ = [
        STDMETHOD(HRESULT, "GetIids", [POINTER(c_uint32), _PTR]),
        STDMETHOD(HRESULT, "GetRuntimeClassName", [_PTR]),
        STDMETHOD(HRESULT, "GetTrustLevel", [POINTER(c_int32)]),
    ]


# WinRT parameterized IIDs for IIterator and IIterable of struct(Windows.UI.WindowId;u8).
class _WindowIterator(_Inspectable):
    _iid_ = GUID("{BA0A30A1-C082-5671-AC07-7AAA4F269670}")
    _methods_ = [
        STDMETHOD(HRESULT, "get_Current", [POINTER(c_uint64)]),
        STDMETHOD(HRESULT, "get_HasCurrent", [POINTER(ct.c_ubyte)]),
        STDMETHOD(HRESULT, "MoveNext", [POINTER(ct.c_ubyte)]),
        STDMETHOD(HRESULT, "GetMany", [c_uint32, POINTER(c_uint64), POINTER(c_uint32)]),
    ]


class _WindowIterable(_Inspectable):
    _iid_ = GUID("{745698BF-22AD-5C0D-B0E0-07D35A1C9719}")
    _methods_ = [STDMETHOD(HRESULT, "First", [_PTR])]


class _Agile(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = []


class _WindowIds(COMObject):
    """comtypes owns the COM reference counts, including iterators retained by WinRT."""

    _com_interfaces_ = [_WindowIterable, _WindowIterator, _Agile]

    def __init__(self, handles: tuple[int, ...]):
        self._handles = handles
        self._index = 0

    def GetIids(self, this, count, result):
        # The caller owns the returned IID array.
        ids = (GUID * 2)(_WindowIterable._iid_, _WindowIterator._iid_)
        address = _allocate(ct.sizeof(ids))
        if not address:
            return -2147024882  # E_OUTOFMEMORY
        ct.memmove(address, ids, ct.sizeof(ids))
        result[0] = address
        count[0] = len(ids)

    def GetRuntimeClassName(self, this, result):
        result[0] = None  # This collection has no activatable runtime class.

    def GetTrustLevel(self, this, result):
        result[0] = 0

    def First(self, this, result):
        iterator = _WindowIds(self._handles)
        return iterator.IUnknown_QueryInterface(None, ct.pointer(_WindowIterator._iid_), result)

    def get_Current(self, this, result):
        if self._index >= len(self._handles):
            return -2147483637  # E_BOUNDS
        result[0] = self._handles[self._index]

    def get_HasCurrent(self, this, result):
        result[0] = self._index < len(self._handles)

    def MoveNext(self, this, result):
        self._index += 1
        self.get_HasCurrent(this, result)

    def GetMany(self, this, capacity, items, result):
        batch = self._handles[self._index:self._index + capacity]
        for i, hwnd in enumerate(batch):
            items[i] = hwnd
        self._index += len(batch)
        result[0] = len(batch)


class _Size(ct.Structure):
    _fields_ = [("width", c_int32), ("height", c_int32)]


class _Texture(ct.Structure):
    _fields_ = [(key, c_uint32) for key in (
        "width", "height", "levels", "array", "format", "samples", "quality", "usage", "bind", "access", "misc",
    )]


class _Mapped(ct.Structure):
    _fields_ = [("data", c_void_p), ("pitch", c_uint32), ("depth", c_uint32)]


def _bind(dll, name, result, *params):
    fn = getattr(dll, name)
    fn.argtypes = params
    fn.restype = result
    return fn


_rt = ct.WinDLL("combase")
_d3d = ct.WinDLL("d3d11")
_allocate = _bind(ct.WinDLL("ole32"), "CoTaskMemAlloc", c_void_p, ct.c_size_t)
_initialize = _bind(_rt, "RoInitialize", c_int32, c_int32)
_uninitialize = _bind(_rt, "RoUninitialize", None)
_string = _bind(_rt, "WindowsCreateString", c_int32, ct.c_wchar_p, c_uint32, _PTR)
_delete = _bind(_rt, "WindowsDeleteString", c_int32, c_void_p)
_factory = _bind(_rt, "RoGetActivationFactory", c_int32, c_void_p, c_void_p, _PTR)
_device = _bind(_d3d, "D3D11CreateDevice", c_int32, c_void_p, c_uint32, c_void_p, c_uint32,
                c_void_p, c_uint32, c_uint32, _PTR, c_void_p, _PTR)
_bridge = _bind(_d3d, "CreateDirect3D11DeviceFromDXGIDevice", c_int32, c_void_p, _PTR)


def _check(hr):
    if hr < 0:
        raise CaptureUnavailable(hresult=hr)


def _method(obj, slot, *types, result=c_int32):
    table = ct.cast(obj, POINTER(POINTER(c_void_p))).contents
    return ct.WINFUNCTYPE(result, c_void_p, *types)(table[slot])


def _keep(stack: ExitStack, ref: c_void_p):
    if not ref.value:
        raise CaptureUnavailable()
    stack.callback(_method(ref, 2, result=c_uint32), ref)  # IUnknown.Release
    return ref


def _output(stack, fn, *args):
    ref = c_void_p()
    _check(fn(*args, byref(ref)))
    return _keep(stack, ref)


def _query(stack, obj, iid: GUID, *, optional=False):
    ref = c_void_p()
    hr = _method(obj, 0, c_void_p, _PTR)(obj, byref(iid), byref(ref))
    if optional and hr & 0xFFFFFFFF == 0x80004002:  # E_NOINTERFACE
        raise ExclusionUnavailable()
    _check(hr)
    return _keep(stack, ref)


def _closable(stack, obj):
    closer = _query(stack, obj, GUID("{30D5A829-7FA4-4026-83BB-D75BAE4EA99E}"))
    stack.callback(_method(closer, 6), closer)
    return obj


def _activation(stack, name: str, iid: GUID):
    name = "Windows.Graphics.Capture." + name
    value = c_void_p()
    _check(_string(name, len(name), byref(value)))
    try:
        return _output(stack, _factory, value, byref(iid))
    finally:
        _delete(value)


def _value(obj, slot, kind):
    value = kind()
    _check(_method(obj, slot, POINTER(kind))(obj, byref(value)))
    return value


class _WindowInterop:
    """Windows.UI.Interop.h uses a Windows.UI.WindowId containing one UINT64."""

    def __init__(self):
        try:
            # OneCoreUAP.lib in the Windows 26100 SDK imports these two functions.
            dll = ct.WinDLL("ext-ms-win-windowing-external-l1-1-0.dll")
            self._id = _bind(dll, "GetWindowIdFromWindow", c_int32, c_void_p, POINTER(c_uint64))
            self._hwnd = _bind(dll, "GetWindowFromWindowId", c_int32, c_uint64, _PTR)
        except (FileNotFoundError, AttributeError):
            raise ExclusionUnavailable() from None

    def ids(self, handles: tuple[int, ...]) -> tuple[int, ...]:
        values = []
        for hwnd in handles:
            value, check = c_uint64(), c_void_p()
            _check(self._id(hwnd, byref(value)))
            _check(self._hwnd(value, byref(check)))
            if not value.value or check.value != hwnd:
                raise CaptureUnavailable()
            values.append(value.value)
        return tuple(values)


def _exclude(stack: ExitStack, session, display, values: tuple[int, ...]) -> int:
    # Configure the session before StartCapture, then verify its IVectorView.
    ids = _WindowIds(values).QueryInterface(_WindowIterable)
    iteration = c_uint64()
    _check(_method(display, 6, c_void_p, POINTER(c_uint64))(display, ids, byref(iteration)))
    view = _output(stack, _method(display, 7, _PTR), display)
    if _value(view, 7, c_uint32).value != len(values):
        raise CaptureUnavailable()
    seen = set()
    for i in range(len(values)):
        value = c_uint64()
        _check(_method(view, 6, c_uint32, POINTER(c_uint64))(view, i, byref(value)))
        seen.add(value.value)
    config = _query(stack, session, _SESSION7)
    if seen != set(values) or _value(config, 6, c_uint64).value != iteration.value:
        raise CaptureUnavailable()
    return iteration.value


class _Device:
    def __init__(self, stack, size):
        self.size = size
        native, context = c_void_p(), c_void_p()
        # D3D11_CREATE_DEVICE_BGRA_SUPPORT. Try hardware first, then WARP.
        for driver in (1, 5):
            hr = _device(None, driver, None, 32, None, 0, 7, byref(native), None, byref(context))
            if hr >= 0:
                break
        _check(hr)
        _keep(stack, native)
        self.context = _keep(stack, context)
        dxgi = _query(stack, native, GUID("{54EC77FA-1377-44E6-8C32-88FD5F44C84C}"))
        self.device = _output(stack, _bridge, dxgi)
        desc = _Texture(*size, 1, 1, _BGRA8, 1, 0, 3, 0, 0x20000, 0)  # STAGING, CPU_ACCESS_READ
        create = _method(native, 5, POINTER(_Texture), c_void_p, _PTR)
        self.staging = _output(stack, create, native, byref(desc), None)

    def read(self, stack, frame, pixels) -> None:
        surface = _output(stack, _method(frame, 6, _PTR), frame)
        access = _query(stack, surface, GUID("{A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1}"))
        iid = GUID("{6F15AAF2-D208-4E89-9AB4-489535D34F9C}")
        texture = _output(stack, _method(access, 3, c_void_p, _PTR), access, byref(iid))
        desc = _Texture()
        _method(texture, 10, POINTER(_Texture), result=None)(texture, byref(desc))
        width, height = self.size
        if ((desc.width, desc.height) != self.size or desc.format != _BGRA8 or desc.samples != 1
                or desc.levels != 1 or desc.array != 1 or len(pixels) != width * height * 4):
            raise CaptureUnavailable()
        ctx = self.context
        _method(ctx, 47, c_void_p, c_void_p, result=None)(ctx, self.staging, texture)  # CopyResource
        mapped = _Mapped()
        read = _method(ctx, 14, c_void_p, c_uint32, c_uint32, c_uint32, POINTER(_Mapped))
        _check(read(ctx, self.staging, 0, 1, 0, byref(mapped)))  # D3D11_MAP_READ
        try:
            row = width * 4
            if not mapped.data or mapped.pitch < row:
                raise CaptureUnavailable()
            if mapped.pitch == row:
                ct.memmove(pixels, mapped.data, len(pixels))
            else:
                for y in range(height):
                    ct.memmove(ct.addressof(pixels) + y * row, mapped.data + y * mapped.pitch, row)
        finally:
            _method(ctx, 15, c_void_p, c_uint32, result=None)(ctx, self.staging, 0)  # Unmap


class _Monitor:
    name = b"wgc"

    def __init__(self, stack: ExitStack, layout: Layout):
        self.size = layout.size
        primary = next(m for m in layout.monitors if m.bounds == (0, 0, *self.size))
        interop = _activation(stack, "GraphicsCaptureItem", GUID("{3628E81B-3CAC-4C60-B7F4-23CE0E0C3356}"))
        self.item = _output(stack, _method(interop, 4, c_void_p, c_void_p, _PTR),
                            interop, primary.handle, byref(_ITEM))  # CreateForMonitor
        self._verify_size(self.item, 7)
        self.d3d = _Device(stack, self.size)
        self.factory = _activation(stack, "Direct3D11CaptureFramePool",
                                   GUID("{589B103F-6BBC-5DF5-A991-02E28B3B66D5}"))
        with ExitStack() as probe:
            self.session(probe, probe=True)  # No StartCapture during capability detection.
        self.windowing = _WindowInterop()

    def _verify_size(self, obj, slot):
        size = _value(obj, slot, _Size)
        if (size.width, size.height) != self.size:
            raise CaptureUnavailable()

    def session(self, stack, *, probe=False):
        create = _method(self.factory, 6, c_void_p, c_int32, c_int32, _Size, _PTR)
        pool = _closable(stack, _output(stack, create, self.factory, self.d3d.device, _BGRA8, 1, _Size(*self.size)))
        session = _closable(stack, _output(stack, _method(pool, 10, c_void_p, _PTR), pool, self.item))
        display = _query(stack, session, _DISPLAY_SESSION, optional=probe)
        if probe:
            _query(stack, session, _SESSION7, optional=True)
        return pool, session, display

    def capture(self, handles: tuple[int, ...], epoch: int, pixels) -> None:
        # Each observation has its own pool, so idle time cannot accumulate
        # desktop frames and no previous observation can satisfy this request.
        with ExitStack() as stack:
            pool, session, display = self.session(stack)
            cursor = _query(stack, session, GUID("{2C39AE40-7D2E-5044-804E-8B6799D4CF9E}"))
            _check(_method(cursor, 7, ct.c_ubyte)(cursor, 0))
            expected = _exclude(stack, session, display, self.windowing.ids(handles))
            _check(_method(session, 6)(session))  # StartCapture
            self._next(pool, expected, pixels)

    def _next(self, pool, expected: int, pixels) -> None:
        deadline = time.monotonic() + 2.0
        take = _method(pool, 7, _PTR)
        while time.monotonic() < deadline:
            ref = c_void_p()
            _check(take(pool, byref(ref)))
            if not ref.value:
                time.sleep(0.003)
                continue
            with ExitStack() as stack:
                frame = _closable(stack, _keep(stack, ref))
                generation = _value(_query(stack, frame, _FRAME3), 6, c_uint64).value
                if generation != expected:
                    continue
                self._verify_size(frame, 8)
                self.d3d.read(stack, frame, pixels)
                return
        raise CaptureUnavailable()


@contextmanager
def MonitorCapture(layout: Layout):
    with ExitStack() as stack:
        # The capture process imports comtypes on this thread in its default STA.
        _check(_initialize(0))
        stack.callback(_uninitialize)
        yield _Monitor(stack, layout)
