# Switch remote visibility from the Windows tray

- **Date** 2026-12-27
- **Status** Accepted, with the Settings opt-in [superseded by the combined switch](2026-12-27-include-settings-in-remote-visibility.md)

## Context and evidence

Users connecting to an existing Windows session can reach the tray but may
not see the protected orb or annotations. Launch flags alone require a restart
and the daemon cannot learn about later changes from its startup environment.

## Decision and trade-offs

In real desktop mode the native tray can share the orb and annotation window
for the current session. Settings and setup require a separate opt-in. Turning
sharing off protects all four windows. Keep the launch defaults, model routes
and input permissions unchanged. Never write this choice to the profile.

The shell changes window capture protection in place and updates the sharing
indicators. Windows capture can also expose shared content to recordings.
Check the launching shell's live window affinity when masking the HUD and
avoid painting an already captured annotation layer twice. A remote tool may
use a different capture method, so its actual view needs a separate check.

## Migration and rollback

No configuration migration is needed. Uncheck the tray item to restore
protection or quit and relaunch with the existing private defaults. To roll
back the feature remove the menu, status updates and live affinity checks
together and retain the existing launch switches.
