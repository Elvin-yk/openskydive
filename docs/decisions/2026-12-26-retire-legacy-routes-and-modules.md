# Retire legacy routes, adapters, and unused client modules

- **Date:** 2026-12-26
- **Status:** Accepted

## Context and evidence

Over multiple experimental iterations, OpenSkydive accumulated several superseded routes, provider overlays, and local helper modules that are no longer on any active desktop or gateway path:

1. **Holo4 gateway adapter & client preset** (`holo4` provider/profile, `openskydive/gateway/holo4.py`) — superseded by `qwen4` (`Qwen/Qwen4-35B-A3B`).
2. **Legacy `local-realtime` vLLM adapter & `native-realtime` profile** (`openskydive/gateway/local_realtime.py`, `native-realtime` preset) — superseded by Architecture B `continuous` (`local-omni`, `qwen-stream`, `tlive-omni`).
3. **Flash desktop overlay & thinking/HD-points toggles** (`openskydive/providers/flash.py`, `openai_json_format=flash`, `flash_thinking`, `openai_hd_points`) — superseded by the standard `compact` and `normalized` direct OpenAI-compatible formats.
4. **L1/L2/L3 client tiering wrapper** (`openskydive/tiers.py`, `tier_mode`, `l2_*`, `skip_duplicate_l2`) — superseded by single-source-per-turn direct/gateway inference plus L0 local shortcuts.
5. **Local in-process Holo worker & HTTP route** (`openskydive/client/holo.py`, `openskydive/holo_worker.py`, `desktop/src/shared/holo.ts`, `local://holo`, `/api/holo`) — unused by active desktop settings and replaced by explicit HTTP grounders (`grounder_base_url`) or visual gateway models.
6. **Whole-clip WAV turn submission** (`voice_input=clip`, `audio/wav` branch in `/api/session/start`, `startVoiceClip`) — superseded by streaming ASR (`stream` / `gateway`) for A and incremental audio (`native`) for B `continuous`.
7. **Legacy settings importer & local macros toggle** (`openskydive/settings_import.py`, `/api/settings/import`, `local_macros`) — superseded by the simplified Settings/Welcome setup and pre-model L0 shortcuts.

Keeping these dormant modules wired through `Settings`, `routing.py`, `agent.py`, `server.py`, `connection.ts`, and `HudApp.tsx` increased maintenance surface, test coupling, and UI complexity without serving active users.

## Decision and trade-offs

- Delete the retired source modules, their dedicated desktop panels/helpers, and their dedicated unit tests, while preserving shared low-level grounding utilities (`holo_grounding.py`, `holo_embeddings.py`, `holo_prefill.py`, `gateway/holo_visual.py`) that remain required by `qwen-stream`, `vllm`, and `training/eval_holo.py`.
- Remove the retired fields from `Settings` and `ClientSettings`, the `holo4` entry from `PROVIDER_DEFAULTS`, `"clip"` from `VOICE_INPUTS`, and the retired presets (`Holo4 gateway`, `Realtime compatible`) from `CONNECTION_PRESETS`.
- Keep all `training/` scripts and historical benchmark artifacts untouched.

## Migration and rollback

- **Config compatibility:** `Settings.update()` and `load_settings()` ignore unknown keys, so existing `config.json` files containing retired keys (`tier_mode`, `l2_*`, `flash_thinking`, `openai_hd_points`, `holo_*`, `local_macros`) remain readable without manual migration.
- **Active replacements:** Use `deepseek-flash` with `compact` or `normalized` for direct API, `qwen4` or `step` for Architecture A gateways, `continuous` for Architecture B, and local SenseVoice (`stream`) or gateway ASR (`gateway`) for speech.
- **Rollback:** Revert this commit in git to restore the retired modules, routes, and tests cleanly.
