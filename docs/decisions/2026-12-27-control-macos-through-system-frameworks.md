# Control macOS through system frameworks

- **Date:** 2026-12-27
- **Status:** Accepted. Unit tests cover the calls. Input, takeover and capture on a Mac with granted permissions still need a check.

## Context and evidence

The Windows client moves the pointer visibly, notices when the user takes over, knows which window has the focus and keeps its own windows out of the model's image. The macOS client started `cliclick`, `osascript` and `screencapture` for each step and had none of these.

- `cliclick` cannot click the middle button, hold or drag with the right button, scroll sideways or by pixels, or hold a chord. The action list still offered them. System Events cannot type characters that are missing from the keyboard layout, such as Chinese.
- Takeover detection, double Escape, the protected-window check and the confirmation for Enter in a terminal or chat had no input on macOS and never applied.
- On macOS 26 the annotation window started below the menu bar and was 33 points too short, so every mark was displaced. An application that had shown the orb's input box stayed in front after the box closed, and the user's application did not get the keyboard back.
- An annotation from a daemon without the desktop app created a Tk window outside the main thread. macOS ends the process when that happens.

## Decision and trade-offs

- Call Core Graphics, Accessibility and ScreenCaptureKit through `ctypes` in [`mac_native.py`](../../openskydive/backends/mac_native.py). This adds no package and no helper process. The existing passive permission checks still run before each press and each piece of typed text.
- Mark every event the client posts. A listen-only event tap treats any other pointer input as the user, including input from remote control software. It cannot delay or change events. The client reads the state of Escape and no other key.
- Leave the client out of model images by process with ScreenCaptureKit on macOS 14 and later. Recent systems can ignore a window's own request to stay out of captures. If this fails, use `screencapture` and paint over the client's windows. Pointer input follows the [Windows rule](2026-12-28-separate-pointer-and-capture-visibility.md): refuse a point where a client window would take the click, and let the orb move away once.
- Make the orb a panel. The user's application stays active while the orb takes keys, so the operating system can no longer tell the daemon who has the keyboard. The page reports it with a new `shell_focus` message on the local socket. The daemon refuses to type while the client has the focus. Only the macOS page sends the message.
- Review Command shortcuts by their macOS meaning. Command+L and Command+R select the address and reload a page there, so they no longer ask. Quit, lock, log out, force quit and empty the Trash do. Command+W in a terminal asks as Ctrl+W does.
- Offer the remote visibility switch on macOS as on Windows, with the setup guide as a separate choice. Keep the private default on macOS.
- Stop bundling `cliclick`, and remove the Apple Events description from the app, because nothing uses them.

We rejected PyObjC, which adds a large dependency for a few calls, and a compiled helper, which needs its own permission entry and signature. We rejected switching the user's input source before typing, because it changes a setting outside the task.

## Known gaps

- Letters typed while a Chinese or Japanese input method is active can end up in its composition window.
- [Control matching through Accessibility](2026-12-27-match-macos-controls-through-accessibility.md) covers the front window. It leaves out the menu bar, open menus, list rows and controls without a name.

## Migration and rollback

Saved settings do not change. A source installation no longer needs `cliclick`. The app needs the same Screen Recording and Accessibility permissions, and no longer asks to control System Events. An older daemon answers `shell_focus` with an unknown message error, so update the shell and the daemon together. To roll back, revert this change as a whole, including the release script, which restores the external tools.
