# Holo4-35B-A3B desktop client preset

> **Legacy experimental preset.** The new first-class base model preset is
> **A · Qwen4 gateway**; see [QWEN4_CLIENT.md](QWEN4_CLIENT.md) and
> [QWEN4_INTEGRATION.md](QWEN4_INTEGRATION.md). The **A · Holo4 gateway** preset
> remains available for compatibility.

This note describes the desktop client/settings/HUD/connection adaptation for the
previous **Holo4-35B-A3B** base model (`Hcompany/Holo4-35B-A3B`, Apache-2.0).
The gateway-side adapter and its limits are documented in
[Holo4 gateway integration](HOLO4_INTEGRATION.md). The existing TLive-Omni,
Qwen and Holo 3.1 client paths remain unchanged.

## Preset and saved fields

| Item | Value |
| --- | --- |
| Desktop preset | **A · Holo4 gateway** (turn-based / Step gateway) |
| `gateway_profile` | `holo4` (explicitly selects the Holo4 adapter; the gateway also accepts `step`/`auto` when Holo4 is the configured provider) |
| Optional `gateway_frame_width` | `0` auto (default, existing loopback/remote rules), `1280` 720p, `1920` 1080p |
| Loaded profile | Architecture A, transport `gateway`, mode `step`, `realtime=false`, `temporal_context=false` |
| Voice fallback | `gateway` ASR or independent `stream`/`whisper` STT; `auto` never selects native audio |

The preset is composed from existing connection fields in
[`desktop/src/shared/connection.ts`](../desktop/src/shared/connection.ts); no
preset or architecture name is persisted. `holo4` is a step profile even if a
stale `realtime` flag is present, matching the client resolver in
[`openskydive/routing.py`](../openskydive/routing.py).

## Settings UI behavior

Selecting **A → Holo4 gateway** shows a Holo4 panel and a **Test Holo4 gateway**
button.

- **Resolution.** `Auto`, `720p (1280px)` and `1080p (1920px)` set
  `gateway_frame_width`. The client passes this as a maximum width request to
  `GatewayClient`; the negotiated gateway `max_frame_width` still caps the
  transmitted frame. Selecting 1080p fails the capability test unless the
  gateway advertises a width of at least 1920 pixels.
- **Capability probe.** Testing posts `probe_session=true` for `holo4`. The
  daemon opens and immediately closes an empty step session (no frame, task or
  audio) and returns adapter capabilities plus `model` and `readiness` metadata
  from `session.created` / `/gateway/v1/health`.
- **Fail-closed capability detection.** The panel requires a non-empty
  canonical `actions` list and an integer `max_actions` in `1..8`. Unknown or
  non-canonical action names are ignored and never advertised; the client only
  claims the negotiated action subset (40 canonical actions are not assumed).
  Missing `confidence`/`mtp`/`crosslink` fields are displayed as undeclared.
- **Output and protocol v2 display.** The panel shows the negotiated output
  format (compact_v2 preset), optional `think:`/`thought:` lines, action chunk
  limit (1–3), response-level confidence metadata (single 0–100 scalar;
  calibrated confidence head separately flagged), MTP metadata, frame width,
  visual budget and readiness.
- **CrossLink / native audio.** A **CrossLink native audio (declared by the gateway)** toggle
  appears only when the gateway advertises `crosslink` or `native_audio`, or
  model `features.audio_crosslink`, or both `audio` and `incremental_audio`.
  Otherwise the UI states that audio is not declared and keeps the external STT
  fallback (`gateway`, `stream` or `whisper`). An explicit native choice is
  rejected after a negative probe and still fails closed at session creation if
  the adapter does not negotiate audio.
- **No task-keyword rules.** Preset selection, capability display and routing
  never inspect task text.

## HUD and connection events

- `think:` / `thought:` output and optional `thought` fields appear as
  `thought` timeline entries.
- Response-level confidence (single finite scalar `0..100`) is validated once
  and displayed on proposals/actions (e.g. `confidence 82.4`); invalid values
  (`>100`, `NaN`, strings, booleans) are ignored. Per-action confidence arrays
  remain rejected by the protocol parser.
- Multi-action responses (1–3 chunks) show the chunk position/count on action
  items (e.g. `Action 1/3`).
- `confidence_decision` events are retained in daemon status for diagnostics.
- `gateway_session` events forward negotiated `capabilities`, `model` identity
  and `readiness`. The HUD shows a `Holo4 · Ready/Not verified/Unavailable` pill for Holo4
  sessions and the task panel shows the same planner/confidence summary.
- Canonical key chords (`meta+r`, `enter`, etc.) are canonicalized by the
  gateway/client protocol parser and pass through the desktop unchanged.

## Safety and rollback

Security defaults and the explicit `policy="off"` option are unchanged. No
model output, confidence value, annotation or capability flag authorizes input.
Changing `gateway_frame_width` is validated to `0`, `1280` or `1920` by the
settings API; invalid saved values normalize to `0` (existing behavior). The
daemon only sends the configured width and still applies the negotiated cap.

To roll back, select a previous preset (for example **A · Step gateway**). The client
writes `gateway_frame_width=0` when leaving Holo4 and the existing provider
routes keep their defaults. Removing the `holo4` provider/adapter returns
`step`/`auto` routing to the previous adapters.

## Verification

```bash
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
node --experimental-strip-types --test desktop/tests/*.test.mjs
python -m pytest tests/test_holo4_client.py tests/test_connection_plan.py tests/test_holo4_gateway.py
```

The focused desktop tests cover the preset fields, frame-width validation,
capability-gated CrossLink audio, fail-closed reports and protocol v2
confidence/chunk/thought display. Python tests cover routing, frame-width
normalization and settings validation, the capability-only probe, fail-closed
profile/audio negotiation, model/readiness forwarding and action-event metadata.
