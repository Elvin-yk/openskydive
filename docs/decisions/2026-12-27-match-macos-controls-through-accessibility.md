# Match macOS controls through Accessibility

- **Date:** 2026-12-27
- **Status:** Accepted. Tests cover a fake tree and an application-owned AppKit window. On one Mac, matching, hints and the recheck also worked on a TextEdit document. Two real clicks went through, and a click on a control that had moved was refused before the press. Other applications and a running task still need a check with the user's permission.

## Context and evidence

On Windows the client can read the controls of the front window through UI Automation. It uses them to refuse a click on a disabled control, to give the safety review a name and a role, and, with separate consent, to send the model a short list of names and centers. macOS had none of this after the move to [system frameworks](2026-12-27-control-macos-through-system-frameworks.md).

[D179](../DECISIONS.md#d179--2026-12-24--remove-post-model-uiapixel-blockers-slim-taskscope-and-disconnect-dead-acceleration-hooks) removed the exact recheck before a Windows click because it blocked valid actions, for example after a label changed. The exact check remains in the reader for tests and benchmarks.

## Decision and trade-offs

- Add a [macOS reader](../../openskydive/backends/mac_ax.py) that reuses the Windows matching, hint filter and controller path. Keep the settings `grounding_anchor` and `share_controls`, the consent bound to one destination, and the `windows_uia` status field. Both settings stay off by default.
- With `share_controls` on, macOS now sends what Windows sends: up to 48 roles, names and centers from the front window, to the recipient of the screenshot. Field values, document text and element identities stay on the computer. Vision-only mode never starts the reader.
- Only read. The reader does not press controls, change values, or switch on the accessibility tree that some applications build on request.
- Leave out password fields, controls that are scrolled away, and controls whose center lies under a menu or another window. Stop after 150 ms and mark the result as partial. Only a complete result can supply hints.
- With `grounding_anchor` on, look at a matched control again on macOS after the pointer arrives and before the first press. Refuse the click only on evidence of a change: another window covers the point, the control is now disabled or has moved away, or a different named control is on top. A new label, a redrawn control or a missing answer lets the click through, which avoids the false stops behind D179. After one refusal the client observes again. After a second in a row it stops the task.

We rejected the exact comparison for live clicks because of D179. We rejected a second set of macOS settings, because the choice and the consent are the same. We rejected native activation, because it is retired on Windows.

## Known gaps

- The menu bar and open menus are not matched. They belong to the application and not to its front window.
- Buttons without a title or a description are left out. Applications built on Chromium or Electron can report few controls or none.
- Rows of lists and tables are not matched. Windows matches them by name.

## Migration and rollback

Saved settings do not change. The switch for control summaries now also appears on macOS. If a configuration file already contains consent for the current destination, sharing starts with this version. To roll back, turn off both settings, or remove the reader from the macOS runtime. Windows is not affected.
