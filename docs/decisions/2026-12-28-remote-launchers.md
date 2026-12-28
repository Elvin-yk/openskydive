# Apply the Windows sharing default to the remote launch scripts

- **Date** 2026-12-28
- **Status** Accepted
- **Related decision** [Separate model observations from desktop sharing](2026-12-27-isolate-model-frames.md)

## Context and evidence

Both npm remote commands forced the orb capture flag to 1. That overrode
explicit protection and selected the individual-window path, so a Windows
user who chose remote access could see fewer windows than with ordinary
startup. A remote test of Settings and a sketch needs all three windows.

## Decision and trade-offs

Use the same sharing default as ordinary Windows startup when this shell
starts its own real desktop daemon. The daemon masks its shell controls.
The orb, annotations and Settings are visible to remote viewers and screen
recorders, including visible configuration fields. The setup guide remains
protected. Explicit per-window choices take precedence. The Holo example
sets the orb flag itself and retains separate consent for Settings.

On other platforms and when attaching to a separately launched daemon,
the remote commands keep the previous orb-only default. An external daemon
may see the orb. Ordinary startup with an external daemon stays private.
No model route, media destination or input permission changes.

## Alternatives, migration and rollback

Setting all three environment flags in npm would override individual
privacy choices and open Settings automatically. Removing the commands
would break existing scripts. Keep their names and the vision-only variant.
Restart to apply the change. To reproduce the earlier window selection,
set the orb capture flag to 1 and the overlay and Settings flags to 0.
To protect all three, clear the combined tray check mark or launch with
all three flags set to 0.
