# Harden local daemons, gateway admission, and `open_app` safety

- **Date:** 2026-12-24
- **Status:** Accepted

## Context

A repository quality and security audit identified several concrete risks outside `training/`:

1. The local daemon (`openskydive/server.py`) accepted cross-port loopback origins and did not reject non-loopback `Host` headers on loopback binds (DNS rebinding), nor did Electron supply a per-launch bearer token when spawning the daemon.
2. The standalone inference gateway (`openskydive/gateway/server.py`) had no browser `Origin`/`Host`/`Sec-Fetch-Site` checks when running without `--token`, allowed unbounded multipart field reads (`language`/`model`), capped raw uploads at 8 MiB instead of 15 MiB, stored raw bearer tokens in `owner_principal`, and lacked per-connection session caps and idle session reclamation.
3. Under the default `balanced` policy (`openskydive/safety.py`), `open_app` returned `allow` for arbitrary local executables, scripts, system tools, and UNC network share paths (and `RealRuntime` on Windows/Linux passed them directly to `os.startfile`, `subprocess.Popen`, or `xdg-open` without `--`).
4. `RealRuntime.input_obscured` omitted `middle_click`, `mouse_down`, `mouse_up`, and intermediate `drag` waypoints, allowing pointer actions onto the HUD window.

## Decision

- **Daemon origin and token protection:** Reject non-loopback `Host` headers on loopback requests, remove the permissive cross-port loopback CORS fallback in favor of an explicit `OPENSKYDIVE_ALLOWED_ORIGINS` allowlist, and support an optional `OPENSKYDIVE_DAEMON_TOKEN` bearer token (automatically generated per spawn by Electron and forwarded to the HUD, Settings, and Web Console).
- **Standalone gateway hardening:** Reject foreign/non-loopback browser origins and DNS-rebinding `Host` headers when `auth_tokens` is empty; refuse non-loopback unauthenticated CLI binds unless `OPENSKYDIVE_GATEWAY_ALLOW_UNAUTHENTICATED=1`; hash tokens before storing `owner_principal`; prune expired/idle sessions before enforcing `max_sessions`; and enforce per-connection session caps (`--max-sessions-per-connection`).
- **Bounded audio uploads:** Consolidate daemon and gateway upload parsing into `openskydive.providers.transcription.read_audio_upload` with strict total-byte, part-count, and field-length limits, and raise the gateway `client_max_size` to accommodate 15 MiB raw uploads.
- **`open_app` and HUD occlusion guards:** Under `balanced`, block UNC network share paths and `BLOCK_PATTERNS` for `open_app`, and require confirmation for filesystem paths, scripts/executables, flags, sensitive apps, and shell/admin tools; defend in depth in `RealRuntime` (`os.startfile` UNC block and Linux `xdg-open --`); and include `middle_click`, `mouse_down`, `mouse_up`, and `drag.path` waypoints in `input_obscured`.

## Trade-offs and alternatives

- **Strict allowlist vs. arbitrary loopback CORS:** Allowing any localhost port simplified dev tooling but enabled any local web app to disable `policy="off"`. Passing `OPENSKYDIVE_ALLOWED_ORIGINS` from Electron keeps the packaged and dev shell working cleanly without exposing the daemon to unrelated local servers.
- **No changes to `training/`:** Training scripts and their helper modules remain untouched.
- **Compatibility:** Direct Python tests and local CLI clients without an `Origin` header continue to work when `OPENSKYDIVE_DAEMON_TOKEN` is unset.

## Migration and rollback

- Existing configurations remain readable. No config schema version change is required.
- Standalone gateway operators binding to non-loopback interfaces should pass `--token <secret>` (or explicitly opt in with `OPENSKYDIVE_GATEWAY_ALLOW_UNAUTHENTICATED=1` in trusted networks).
- Roll back by reverting the commits for this change set.
