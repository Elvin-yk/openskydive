# Publish a self-contained macOS app

- **Date:** 2026-12-24
- **Status:** Accepted, without `cliclick` since [native macOS control](2026-12-27-control-macos-through-system-frameworks.md)

## Context and evidence

GitHub Releases carried a Windows portable ZIP and Python archives. On a Mac, people had to clone the repository, install Python and Node.js, and start the client from a terminal. Pointer input also needs `cliclick`, which macOS does not include. An app opened from Finder would not find a Homebrew copy on its minimal `PATH`.

## Decision and trade-offs

- Build `OpenSkydive-<version>-macos-arm64.dmg` with [`scripts/release_macos.py`](../../scripts/release_macos.py). It contains Electron, the compiled client, CPython 3.13 with the locked wheels, and `cliclick` compiled from its pinned source. The daemon receives the bundled tool directory first on `PATH`. Actions still go through the existing runtime and its checks.
- A release now requires four files. The publisher verifies the Windows and macOS manifests separately, then publishes one `SHA256SUMS`. A missing or changed disk image stops the release.
- Build the image for rehearsals and tags only, because Arm64 runners are scarce. A packaging regression can therefore stay hidden until the next rehearsal.
- Sign ad hoc. The project will not pay for the Apple Developer Program, so it has no Developer ID and cannot notarize. Building and publishing need no Apple account or signing secret. Gatekeeper blocks the first launch until the user approves the app in System Settings. macOS can also ask for Screen Recording and Accessibility again after an update, because each build has a different signature.

We rejected a download script that avoids the quarantine flag, since it hides the missing publisher identity. Intel Macs stay on the source installation until someone can verify that build. We also rejected Developer ID signing and notarization because they need the paid membership. A sponsor's identity could replace the ad hoc signature later without changing the bundle.

## Migration and rollback

Source launches, saved settings and the Windows bundle keep their behavior. The app uses the same profile directory as a source launch. To roll back, remove the `macos-app` job, its outputs, and the macOS lines in the release workflow. Users can return to a source launch and keep their profile.
