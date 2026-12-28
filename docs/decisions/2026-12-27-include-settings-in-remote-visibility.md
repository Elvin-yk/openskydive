# Include Settings in the Windows remote visibility switch

- **Date** 2026-12-27
- **Status** Accepted, and [extended to macOS](2026-12-27-control-macos-through-system-frameworks.md)
- **Supersedes** The separate Settings opt-in in [the tray visibility decision](2026-12-27-toggle-remote-visibility.md)

## Context and evidence

During remote testing, a user could see the orb and marks but could not see
Settings after opening it. Reopening the tray to enable a second switch made
the settings window look unresponsive.

## Decision and trade-offs

Name the orb, annotations and Settings in one native checkbox. Apply the
choice to open windows and to windows created later. Switching visibility
preserves the draft, focus and open state. Anyone seeing the shared desktop
may also see configuration fields. Keep the sharing indicator and the
existing safeguards around model observations and task submission.

The setup guide accepts credentials. Keep it protected on Windows until the
user explicitly shares it. Turning the main switch off also resets that
choice. A private launch stays private. Existing launch flags can still
select individual windows. The combined checkbox is checked only when all
three named windows allow capture.

## Migration and rollback

No profile change is needed. Existing Windows users who previously shared
the setup guide at startup can enable it from the tray after sharing Settings.
Uncheck the main item to restore protection. Reverting the menu and window
initialization restores the previous separate Settings opt-in.
