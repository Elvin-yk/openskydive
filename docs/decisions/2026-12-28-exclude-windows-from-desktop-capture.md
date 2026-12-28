# Exclude the Windows shell from each local desktop observation

- **Date** 2026-12-28
- **Status** Accepted
- **Supersedes** The Windows masking and shared ink reconstruction in [model frame isolation](2026-12-27-isolate-model-frames.md)
- **Related** [Remote visibility](2026-12-27-include-settings-in-remote-visibility.md) and [pointer targeting](2026-12-28-separate-pointer-and-capture-visibility.md)

## Context and evidence

A filled rectangle loses information beneath the orb and can attract a drawing
proposal. Window-wide capture protection can remove the controls from other
people's remote views. Hiding and showing the windows for every observation
can flicker. Reassembling individual application windows can reveal covered
content and miss menus or desktop composition.

On Windows 11 build 22631.6199 the monitor session rejected the WGC display
exclusion interface. With a windowed Magnification control, a 352 by 144
synthetic region matched its moving reference in 32 native and 48 Electron
observations after exclusion settled. In separate tests, 16 of 20 immediate
reads after changing the filter still showed the previous composition.
After one compositor flush, zero of 20 did. Registering hidden windows once
was insufficient even when the handles read back correctly. Reapplying the
list after show restored the expected pixels. These samples cover one device,
one display and a small region. They cannot establish universal isolation,
full-display throughput or visibility in a particular remote client.

With the capture worker and three independent Electron fixtures, the same
area matched 24 changing backgrounds, a move, six hide/show transitions
that reused the original handles and four changes of window protection.
A separate WGC test read back four
synthetic window frames correctly. That test did not exercise monitor
exclusion. A real monitor session on this build returned `E_NOINTERFACE`.
The WGC list, configuration and stale-frame tests use simulated responses.
Native exclusion still needs the [hardware check](../EVALUATION.md#desktop-annotation-checks)
on a system that exposes it.

## Decision and trade-offs

The Windows daemon launched by the shell requests a clean primary display
before any driver, preview or recorder receives an image. Exclude the
launching process's visible top-level windows, including the annotation
renderer. Only project the current drawing's validated marks, once, on the
fresh desktop. The model can now see the actual desktop behind our controls.
Users must keep sensitive material off the desktop even under the orb.
Window identities stay local. Preserve foreground blocking, physical target
checks and the user's independent remote-sharing preference.

On build 26100 and newer probe a real monitor session for
[per-session exclusion](https://learn.microsoft.com/en-us/uwp/api/windows.graphics.capture.idisplaygraphicscapturesession.setwindowexclusionlist?view=winrt-26100).
Resolve [WindowId](https://learn.microsoft.com/en-us/windows/win32/api/windows.ui.interop/nf-windows-ui-interop-getwindowidfromwindow)
values through Windows and check the reverse mapping. Verify the configured
list and frame configuration. Older builds and systems without that
capability use a hidden [Magnification control](https://learn.microsoft.com/en-us/windows/win32/api/magnification/nf-magnification-magsetwindowfilterlist).
Its [pixel callback](https://learn.microsoft.com/en-us/windows/win32/api/magnification/nf-magnification-magsetimagescalingcallback)
is deprecated. Isolate the native work, synchronize and discard transitional
frames, and invalidate observations across window or display changes.
The 64-bit helper keeps native objects on one thread. It starts on demand,
closes each WGC session after one accepted frame and leaves system capture
indicators under Windows control. Process startup and fresh sessions cost
time. A long-lived WGC session would capture while idle and keep queued
frames that precede the observation.
Withhold a frame if the filter, device or session cannot be verified.
Neither a successful API call nor a delay guarantees exclusion. Desktop
composition, display changes and window events still have timing limits.

## Migration and rollback

Restart the shell and its daemon together. No client fields, model protocol,
media recipient, action permissions or remote-sharing defaults change.
Standalone daemons have no launching shell to exclude. Restore the previous
Windows capture and projection behavior together to roll back. The tray can
still enable window-wide protection for compatible capture applications.
