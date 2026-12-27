# Qwen4-35B-A3B gateway integration

This note maps the next-architecture base model **Qwen4-35B-A3B**
([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and the FP8 checkpoint
[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), Apache-2.0) onto
the existing OpenSkydive gateway and provider stack. It is an additive **experimental**
preset and the new first-class route for the Qwen4 architecture. The legacy
[Holo4 gateway](HOLO4_INTEGRATION.md) preset and all existing TLive-Omni, Qwen and
Holo 3.1 routes keep their defaults and behavior.

Qwen4-35B-A3B is a `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) vision-language
model: 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), hidden size 2048,
27-layer vision tower, 1M native context (`1,048,576` tokens), patch size 16 with merge
size 2. The FP8 checkpoint is about **60.2 GB**. Its Qwen4 tokenizer and processor require
`trust_remote_code`. Weights are not downloaded or bundled by OpenSkydive.

## Verified serving

The verified engine is **SGLang 1.0.1**, serving the FP8 checkpoint through an
OpenAI-compatible loopback endpoint with the Qwen4 reasoning parser and remote code
enabled:

```bash
sglang serve \
  --model-path /data/models/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --reasoning-parser qwen4 \
  --context-length 8192 \
  --mem-fraction-static 0.85
```

On a 96 GB GPU, `--mem-fraction-static 0.88`–`0.90` can be used if the rest of the
system has enough headroom. The gateway does not start or download the model; these
flags are deployment instructions.

**vLLM 0.35.0 native Qwen4 is not usable.** It falls back and fails on
`Qwen4VLProcessor`, so do not use `vllm serve` for this preset. Outside the SGLang
environment, transformers 5.27.1 recognized `qwen4_moe`, but that does not make the
vLLM 0.35.0 path usable. Any other OpenAI-compatible server may work when it exposes
`/v1/models`, `/v1/chat/completions`, image content, the served model alias and the
Qwen4 chat template with `trust_remote_code`.

## Architecture mapping

| Qwen4 / next-architecture piece | OpenSkydive module | Status |
| --- | --- | --- |
| Base model preset and identity/config | [`openskydive/gateway/qwen4.py`](../openskydive/gateway/qwen4.py), provider `qwen4` in [`openskydive/config.py`](../openskydive/config.py) | Implemented (`Qwen4-35B-A3B`, repository, FP8 repository, 40 layers, 30 Gated DeltaNet + 10 Qwen Sparse Attention, hidden 2048, 1M context, 27 vision layers, ~60.2 GB FP8, `trust_remote_code`) |
| OpenAI-compatible SGLang serving | `Qwen4Adapter` (`POST /v1/chat/completions`, `GET /v1/models`) | Implemented for loopback endpoints; SGLang 1.0.1 verified, vLLM 0.35.0 rejected in documentation and not used |
| Image + text prompt | `build_qwen4_messages`, `build_qwen4_user_text`, `prepare_qwen4_image` | Implemented: one image first, then text; system + user messages; 720p/default visual budget |
| Thinking control | `chat_template_kwargs={"enable_thinking": false, "reasoning_effort": "off"}` | Implemented by default; explicit environment overrides are documented below |
| compact_v2 output | `compact` profile parsed by `openskydive.protocol.client_v2.parse_response_v2` | Implemented: optional `think:`/`thought:` line, 1-3 action lines, one trailing `conf=NN.N` |
| JSON / action_tokens compatibility | `json` and `action_tokens` v2 profiles | Implemented through the same negotiated parser; one response-level `confidence` / `<|conf|>` only |
| Action/key canonicalization | `parse_response_v2`, `canonicalize_model_action_keys`, v3 validation | Implemented (`key win+r` → `meta+r`, `return` → `enter`, strict 40-action set) |
| Model identity, config, readiness | `AdapterCapabilities.model`, `Qwen4Adapter.runtime_status()`, `/gateway/v1/health`, `session.created` | Implemented (`unverified` → `ready` / `unavailable`) |
| Native audio CrossLink (240 ms PCM slots) | `Qwen4Adapter` advertises `audio=false`, `incremental_audio=false` | Not implemented. Pair with separate streaming ASR (text) |
| MTP speculative decoding | `AdapterCapabilities.mtp=false`, `mtp_layers=0` | Not implemented and not advertised |
| Calibrated confidence head | Response-level confidence metadata is parsed; `confidence_head=false` | Metadata parsing implemented; calibrated head not attached |
| Optional high-resolution crop | `high_res_crop` rejected; visual budget flag | Not implemented (future opt-in) |

### Prompt, image budget and thinking

`Qwen4Adapter` sends `messages = [system, user]` where `user.content` is
`[{"type":"image_url", ...}, {"type":"text", ...}]` in the image-first order. The
default visual budget is **720p**: `max_width=1280`, `max_pixels=1280*720=921600`,
giving roughly 920 visual tokens at the 16px-patch/2x-merge vision layout. Smaller
frames are not upscaled; larger frames are downscaled without cropping. The budget is
overridable with `--image-max-pixels` or `OPENSKYDIVE_QWEN4_MAX_PIXELS`. Prompt
construction is protocol/history driven and adds no task-keyword rules.

Qwen4 **thinks by default**. Production requests must disable thinking, so the adapter
sends:

```json
"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}
```

The deployment should also run the server with `--reasoning-parser qwen4` as shown in
the launch command. Explicit overrides, intended for experiments only:

- `OPENSKYDIVE_QWEN4_THINKING=1` enables thinking (`enable_thinking=true`). Keep it
  unset (`false`) in production.
- `OPENSKYDIVE_QWEN4_REASONING_EFFORT` accepts `off` (default), `low`, `medium` or
  `high`. Invalid values fail adapter construction.
- `OPENSKYDIVE_QWEN4_CHAT_TEMPLATE_KWARGS=0` omits `chat_template_kwargs` entirely for
  servers that reject the field; configure thinking off as the server default instead.

The compact_v2 system prompt documents canonical `norm1000` coordinates (`0..1000`),
the optional leading `think:`/`thought:` line, the 1-3 action line limit, and one
optional response-level confidence suffix. JSON and action_tokens profiles switch the
prompt to their respective v2 encodings.

Evaluation observed Qwen4 occasionally emitting list or fractional coordinates. The
gateway keeps the generic, fail-closed v2 protocol parser and does not add
model-specific coercion or task-keyword rules; prompts instruct canonical integer
`norm1000` coordinates. Use `compact` (the default) for new trials.

### Capabilities and fail-closed negotiation

`Qwen4Adapter` advertises only what it implements:

- `actions`: the canonical `openskydive.actions.v3.1` set accepted by the negotiated v2 parser.
- `max_actions=3`: up to three actions per response (chunk parsing; **not** a claim of MTP decode).
- `confidence=true`: optional single response-level scalar in `[0, 100]` is parsed and passed
  through; per-action arrays/duplicates are rejected. Can be disabled with
  `OPENSKYDIVE_QWEN4_CONFIDENCE=0`.
- `mtp=false`, `mtp_layers=0`: no MTP decoder is attached or advertised.
- `audio=false`, `incremental_audio=false`: raw PCM and audio-clip requirements fail closed at
  session negotiation; keyboard or separate streaming ASR text still works.
- `streaming_actions=false`, `temporal_frames=1`: responses are validated atomically before any
  action is emitted; one current screenshot per turn.
- `live_vision=true`: continuous sessions receive frames, but audio remains disabled.

Legacy clients remain compatible: the `mtp`/`mtp_layers` capability fields and optional
`model`/`readiness` session metadata are additive. Adapter feature flags default to
`false` when an adapter does not implement the feature; previously registered legacy
routes keep their own tested action sets and behavior.

## Configuration example

Server-side `config.json` (or gateway flags):

```json
{
  "provider": "qwen4",
  "model": "qwen4-35b-a3b",
  "base_url": "http://127.0.0.1:8000/v1"
}
```

Client-side settings only need the gateway address and profile:

```json
{
  "gateway_url": "ws://127.0.0.1:8780/gateway/v1/ws",
  "gateway_profile": "qwen4"
}
```

The gateway also accepts `gateway_profile=step` or `auto` when the gateway provider is
`qwen4`; the explicit `qwen4` profile pins the adapter and A/step semantics.

Environment variables read by `build_default_registry`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENSKYDIVE_QWEN4_FORMAT` | `compact` | Default v2 format: `compact`, `json`, `action_tokens` (clients may negotiate another supported format profile) |
| `OPENSKYDIVE_QWEN4_MAX_ACTIONS` | `3` | 1-3; shared with `max_actions` capability and parser |
| `OPENSKYDIVE_QWEN4_CONFIDENCE` | `1` | Enable optional response-level confidence parsing/prompting |
| `OPENSKYDIVE_QWEN4_MAX_PIXELS` | `921600` | Default 720p visual pixel budget |
| `OPENSKYDIVE_QWEN4_MAX_WIDTH` | `1280` | Negotiated frame width ceiling |
| `OPENSKYDIVE_QWEN4_MAX_TOKENS` | `512` | Generation limit per response |
| `OPENSKYDIVE_QWEN4_TIMEOUT` | `120` | HTTP timeout seconds |
| `OPENSKYDIVE_QWEN4_IMAGE_QUALITY` | `85` | JPEG quality for the prepared frame |
| `OPENSKYDIVE_QWEN4_CHAT_TEMPLATE_KWARGS` | `1` | Send `chat_template_kwargs`; set `0` if the server rejects the field |
| `OPENSKYDIVE_QWEN4_THINKING` | `0` | Experimental override for `enable_thinking`; keep disabled in production |
| `OPENSKYDIVE_QWEN4_REASONING_EFFORT` | `off` | Experimental override: `off`, `low`, `medium` or `high` |
| `OPENSKYDIVE_QWEN4_HIGH_RES_CROP` | `0` | Must remain `0`; `1` fails closed because crop is not implemented |

## Launch commands

Start the verified SGLang server (see above), then start the gateway with a fresh local
preset (the `qwen4` preflight ignores saved cloud endpoints, keys and demo flags and
rejects in-process STT or unrelated Holo/Omni options):

```bash
python -m openskydive gateway \
  --host 127.0.0.1 --port 8780 \
  --provider qwen4 --model qwen4-35b-a3b \
  --base-url http://127.0.0.1:8000/v1 \
  --no-stt --preload
```

Adjust the visual budget for a trial with `--image-max-pixels 262144` (maps to
`OPENSKYDIVE_QWEN4_MAX_PIXELS`). STT is intentionally separate: use a gateway ASR
endpoint, an independent streaming recognizer or Whisper-compatible service from the
client. `--provider qwen4` rejects `--demo`, `--adapter`, `--compact`, `--no-4bit`,
`--api-key*`, `--allowed-actions`, `--kv-mode` other than `auto`, `--sglang-*`,
`--stt-*` backend/URL/model/device options and `--l2-*` options.

Check the identity/readiness and try the virtual desktop:

```bash
curl -s http://127.0.0.1:8780/gateway/v1/health
python -m openskydive run --virtual --vision-only \
  --gateway-url 127.0.0.1:8780 --profile qwen4 --max-steps 3 --json \
  "Point out the Notes icon"
```

`/gateway/v1/health` exposes an `adapters` array with route, Qwen4 model identity/config
(including the SGLang verification note and FP8 weight size) and `readiness.state`
(`unverified`, `ready`, `unavailable`). `session.created` also includes `model` and
`readiness` when the selected adapter provides them.

## Limitations and TODOs

- **Weights/serving.** No 35B weights are downloaded or trained here. The adapter is
  loopback-only and fails closed on a missing/mismatched `/v1/models` entry or response
  model. SGLang 1.0.1 is the verified engine; vLLM 0.35.0 native Qwen4 is not usable.
  Memory, quantization, throughput and latency remain deployment work.
- **Thinking disabled by default.** Production must keep `enable_thinking=false` and
  `reasoning_effort=off`. If a trial enables thinking, also configure the server's
  `--reasoning-parser qwen4` and account for larger, slower responses.
- **Native audio CrossLink.** The adapter advertises no native audio. Future work: add
  240 ms PCM slots through the continuous media extension, feed them to a CrossLink
  audio path, and only then advertise `audio`/`incremental_audio`. Until then, use
  keyboard or separate streaming ASR text.
- **MTP.** No MTP speculative decoder is attached. `max_actions=3` only parses up to
  three actions from one normal response; `mtp` is `false` and `mtp_layers` is `0`.
- **Confidence head.** Response-level `conf=` / `"confidence"` / `<|conf|>` metadata is
  validated and forwarded (and per-action arrays rejected), but no calibrated
  confidence head is attached. Keep `confidence_head=false`.
- **High-resolution crop.** The 720p default is a single downscaled image. Optional
  high-res crop is a future opt-in (currently rejected when requested).
- **Other boundaries.** `streaming_actions=false` (parse the full response before
  proposing), `temporal_frames=1` (no previous-frame pair), no in-flight rolling KV
  control, and no task-keyword heuristics. Multi-turn history is encoded as canonical
  compact_v2 lines; server-side prefix caching is left to SGLang.
