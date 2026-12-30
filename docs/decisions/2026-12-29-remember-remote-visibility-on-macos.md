# Remember the remote visibility switch on macOS

- **Date:** 2026-12-29
- **Status:** Accepted. Tests cover the saved choice, launch flags and an attached daemon. A real remote desktop connection to a Mac still needs a check.
- **Related:** [The Windows tray switch](2026-12-27-toggle-remote-visibility.md), [Settings in the same switch](2026-12-27-include-settings-in-remote-visibility.md) and [macOS control](2026-12-27-control-macos-through-system-frameworks.md)

## Context and evidence

The orb, annotations and Settings start hidden from screen sharing on macOS. The menu bar switch applied to the current launch only. A person who works on a Mac through remote desktop had to turn it on after every start, and could not see the orb until then.

## Decision and trade-offs

- **Save the choice when the user clicks the switch.** The shell writes `remote-visibility` in the Electron user data folder, next to the interface language. Models, pages and the daemon cannot change it.
- **Keep the private default.** A missing, unreadable or unknown value means hidden.
- **Restore it only with a daemon that this shell started**, as Windows does for its visible default. Another daemon does not know which windows belong to the client, so they could enter the model's images.
- **Let launch flags win.** Any `OPENSKYDIVE_*_ALLOW_CAPTURE` value decides the startup state for that launch.
- **Ask for the setup guide each time.** It can show an API key while the user enters it.

**Accepted costs:** After the switch is turned on, later screen sharing also shows task text, approvals and open Settings until the user turns it off. The HUD keeps its "Visible when sharing" notice. If the file cannot be written, the app says that the choice lasts until it quits.

**Alternatives rejected:**

- *Show the windows by default, as on Windows:* a person who shares the screen for another reason would expose task text without choosing to.
- *Store the choice in `config.json`:* the daemon owns that file, and settings requests could then change window protection.

Windows does not change. It starts visible with its own daemon, and turning the switch off still lasts for one launch.

## Migration and rollback

Nothing is saved until the first click, so existing installations stay private. To roll back, remove the read and write in `desktop/electron/main.cjs`. An older version ignores the file.
