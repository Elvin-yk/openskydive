# Simplify desktop Settings and Welcome into three derived connection modes

- **Date:** 2026-12-25
- **Status:** Accepted

## Context and evidence

The desktop Settings and Welcome windows previously exposed two architecture cards, six connection presets, nine mixed service pills (cloud APIs alongside Ollama, Codex CLI, and Scripted demo), seven voice route options, and developer panels on the primary screen. Newcomers had to manually configure local SenseVoice ASR for DeepSeek (which has no `/audio/transcriptions` endpoint) and manually enable `native` audio for continuous full-duplex mode.

Meanwhile, the `compact` fast-action output format at `1920×1080` pixels outperformed `normalized` and `tools` on 4K DeepSeek Flash checks (`40.6 px` average error, `757 ms` median latency), yet the DeepSeek preset still defaulted to `normalized`.

## Decision and trade-offs

1. **Simplified non-technical layout derived from existing fields (`desktop/src/shared/connection.ts`)**
   - Derive `cloud_a` (Architecture A cloud providers), `local_a` (Architecture A Ollama, local loopback HTTP API, or local A gateway), and `local_b` (Architecture B `continuous`) purely from existing persisted fields via `uiModeOf` and `applyUiMode`.
   - Present a 4-card single-column UI in Settings (and unified onboarding in Welcome): **AI model** (**Cloud service (Recommended)** vs **Run on this computer** with **Live audio & screen** or **Local model (Ollama)**), a single **Voice** toggle, plain-language **Permissions**, and read-only **Keyboard shortcuts**.
   - Do **not** persist any UI mode or preset name in `config.json`.
   - Switching options updates draft state only; it never saves, connects, captures, or downloads models.

2. **Sensible newcomer defaults**
   - Default the DeepSeek service preset in `API_SERVICES` to `output: "compact"` (`1920×1080` screenshot pixels). Other formats (`tools`, `normalized`, `pixel`, `norm1000`, `flash`) remain available under Advanced.
   - Auto-configure local SenseVoice CPU streaming ASR (`voice_input: "stream"`, `stt_base_url: "http://127.0.0.1:17881"`, `clearSttKey: true`) when choosing A-mode presets in the simplified UI or on fresh Welcome onboarding. Explicit `"off"` (keyboard only) and custom `"whisper"` / `"stream"` URLs are preserved.
   - Auto-fill `ws://127.0.0.1:17880/gateway/v1/ws` and `voice_input: "native"` when switching to `local_b` (continuous full-duplex). Architecture B never silently falls back to Architecture A.

3. **Progressive disclosure without removing capabilities**
   - Keep a quiet same-page `CompactDestinations` data-destination line and the plain-language Permissions selector visible on the main Settings page.
   - Move custom local APIs, gateway URL/token fields, output-format selectors, `FlashDiagnostics`, `Codex CLI`, `Scripted demo`, `Step`/`Qwen4`/`Holo4` presets and panels, `Holo 3.1` local grounding, legacy gateway routes, `Realtime compatible`, L2 tiering, custom Whisper/STT details, execution toggles (including foreground focus keywords), and `SettingsImport` inside a borderless collapsed **Advanced settings** disclosure that auto-opens whenever `hasAdvancedConfig` detects an active advanced configuration.

**Trade-off:** First-time A-mode users who save with default local voice enabled will be prompted to download SenseVoice and Silero VAD weights from Hugging Face/GitHub unless they switch to Keyboard only before saving.

## Migration and rollback

- Existing `config.json` files remain 100% readable with no schema changes. Existing DeepSeek configs saved as `normalized` or `tools` keep their saved format until changed in Advanced.
- Users who prefer keyboard-only mode or custom Whisper/STT can switch directly inside Voice input or Advanced settings.
- Roll back by reverting this commit; no persisted config migration is needed.
