# Holo4-35B-A3B gateway integration

> **Legacy experimental preset.** The next-architecture base model is now
> Qwen4-35B-A3B; see [QWEN4_INTEGRATION.md](QWEN4_INTEGRATION.md) and
> [QWEN4_CLIENT.md](QWEN4_CLIENT.md). The `holo4` provider and desktop preset
> remain available for compatibility.

This note maps the previous next-architecture base model **Holo4-35B-A3B**
([`Hcompany/Holo4-35B-A3B`](https://huggingface.co/Hcompany/Holo4-35B-A3B), Apache-2.0) onto the
existing OpenSkydive gateway and provider stack. It is an additive **experimental** preset:
the existing TLive-Omni, Qwen, and Holo 3.1 routes keep their defaults and behavior.

Holo4-35B-A3B is built on Qwen3.6-35B-A3B MoE (`Qwen3_5MoeForConditionalGeneration`,
`qwen3_5_moe`): 40 layers (30 Gated-DeltaNet/linear-attention + 10 full-attention), hidden size
2048, 27-layer vision tower, 262,144-token context, patch size 16 with merge size 2. The
checkpoint exposes an OpenAI-compatible chat template that accepts `system` and `user` messages
with images before text and supports `enable_thinking`. Weights are not downloaded or bundled by
OpenSkydive.

## Architecture mapping

| Holo4 / next-architecture piece | OpenSkydive module | Status |
| --- | --- | --- |
| Base model preset and identity/config | [`openskydive/gateway/holo4.py`](../openskydive/gateway/holo4.py), provider `holo4` in [`openskydive/config.py`](../openskydive/config.py) | Implemented (`Holo4-35B-A3B`, repository, base model, layer/vision/context facts, 720p budget) |
| OpenAI-compatible vLLM/SGLang/HF serving | `Holo4Adapter` (`POST /v1/chat/completions`, `GET /v1/models`) | Implemented for loopback endpoints; vLLM 0.35.0 was the Holo pilot engine |
| Image + text prompt | `build_holo4_messages`, `build_holo4_user_text`, `prepare_holo4_image` | Implemented: one image first, then text; system + user messages; 720p/default visual budget |
| compact_v2 output | `compact` profile parsed by `openskydive.protocol.client_v2.parse_response_v2` | Implemented: optional `think:`/`thought:` line, 1-3 action lines, one trailing `conf=NN.N` |
| JSON / action_tokens compatibility | `json` and `action_tokens` v2 profiles | Implemented through the same negotiated parser; one response-level `confidence` / `<|conf|>` only |
| Action/key canonicalization | `parse_response_v2`, `canonicalize_model_action_keys`, v3 validation | Implemented (`key win+r` → `meta+r`, `return` → `enter`, strict 40-action set) |
| Model identity, config, readiness | `AdapterCapabilities.model`, `Holo4Adapter.runtime_status()`, `/gateway/v1/health`, `session.created` | Implemented (`unverified` → `ready` / `unavailable`) |
| Native audio CrossLink (240 ms PCM slots) | `Holo4Adapter` advertises `audio=false`, `incremental_audio=false` | Not implemented. Pair with separate streaming ASR (text) |
| MTP3 speculative decoding | `AdapterCapabilities.mtp=false`, `mtp_layers=0` | Not implemented. Base config declares one Qwen MTP block; no MTP3 stack/head is served or advertised |
| Calibrated confidence head | Response-level confidence metadata is parsed; `confidence_head=false` | Metadata parsing implemented; calibrated head not attached |
| Optional high-resolution crop | `high_res_crop` rejected; visual budget flag | Not implemented (future opt-in) |

### Prompt and image budget

`Holo4Adapter` sends `messages = [system, user]` where `user.content` is
`[{"type":"image_url", ...}, {"type":"text", ...}]` in the training-aligned image-first order. The
default visual budget is **720p**: `max_width=1280`, `max_pixels=1280*720=921600`, giving roughly
920 visual tokens at the 16px-patch/2x-merge vision layout. Smaller frames are not upscaled; larger
frames are downscaled without cropping. Prompt construction is protocol/history driven and adds no
task-keyword rules.

The compact_v2 system prompt documents canonical `norm1000` coordinates (`0..1000`), the optional
leading `think:`/`thought:` line, the 1-3 action line limit, and one optional response-level
confidence suffix. JSON and action_tokens profiles switch the prompt to their respective v2
encodings. `chat_template_kwargs: {"enable_thinking": false}` is sent by default so Holo4's chat
template does not open a hidden `<think>` block; use compact `think:` lines instead.

### Capabilities and fail-closed negotiation

`Holo4Adapter` advertises only what it implements:

- `actions`: the canonical `openskydive.actions.v3` set accepted by the negotiated v2 parser.
- `max_actions=3`: up to three actions per response (chunk parsing; **not** a claim of MTP3 decode).
- `confidence=true`: optional single response-level scalar in `[0, 100]` is parsed and passed
  through; per-action arrays/duplicates are rejected. Can be disabled with
  `OPENSKYDIVE_HOLO4_CONFIDENCE=0`.
- `mtp=false`, `mtp_layers=0`: no MTP3 decoder is attached or advertised.
- `audio=false`, `incremental_audio=false`: raw PCM and audio-clip requirements fail closed at
  session negotiation; keyboard or separate streaming ASR text still works.
- `streaming_actions=false`, `temporal_frames=1`: responses are validated atomically before any
  action is emitted; one current screenshot per turn.
- `live_vision=true`: continuous sessions receive frames, but audio remains disabled.

Legacy clients remain compatible: the new `mtp`/`mtp_layers` capability fields and optional
`model`/`readiness` session metadata are additive. Adapter feature flags now default to `false`
when an adapter does not implement the feature; previously registered legacy routes keep their
own tested action sets and behavior.

## Configuration example

Server-side `config.json` (or gateway flags):

```json
{
  "provider": "holo4",
  "model": "holo4-35b-a3b",
  "base_url": "http://127.0.0.1:8000/v1"
}
```

Client-side settings only need the gateway address and profile:

```json
{
  "gateway_url": "ws://127.0.0.1:8780/gateway/v1/ws",
  "gateway_profile": "step"
}
```

Environment variables read by `build_default_registry`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENSKYDIVE_HOLO4_FORMAT` | `compact` | Default v2 format: `compact`, `json`, `action_tokens` (clients may negotiate another supported format profile) |
| `OPENSKYDIVE_HOLO4_MAX_ACTIONS` | `3` | 1-3; shared with `max_actions` capability and parser |
| `OPENSKYDIVE_HOLO4_CONFIDENCE` | `1` | Enable optional response-level confidence parsing/prompting |
| `OPENSKYDIVE_HOLO4_MAX_PIXELS` | `921600` | Default 720p visual pixel budget |
| `OPENSKYDIVE_HOLO4_MAX_WIDTH` | `1280` | Negotiated frame width ceiling |
| `OPENSKYDIVE_HOLO4_MAX_TOKENS` | `512` | Generation limit per response |
| `OPENSKYDIVE_HOLO4_TIMEOUT` | `120` | HTTP timeout seconds |
| `OPENSKYDIVE_HOLO4_IMAGE_QUALITY` | `85` | JPEG quality for the prepared frame |
| `OPENSKYDIVE_HOLO4_CHAT_TEMPLATE_KWARGS` | `1` | Send `chat_template_kwargs.enable_thinking=false`; set `0` if the server rejects the field and configure its default template instead |
| `OPENSKYDIVE_HOLO4_HIGH_RES_CROP` | `0` | Must remain `0`; `1` fails closed because crop is not implemented |

## Launch commands

Use a loopback OpenAI-compatible server with the served alias `holo4-35b-a3b` (the
`Holo4Adapter` verifies `/v1/models` and the response `model` field). Adjust memory,
quantization, tensor parallel size, and context length for your hardware; the pilot engine was vLLM
0.35.0.

vLLM:

```bash
vllm serve Hcompany/Holo4-35B-A3B \
  --served-model-name holo4-35b-a3b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192
```

SGLang:

```bash
python -m sglang.launch_server \
  --model-path Hcompany/Holo4-35B-A3B \
  --served-model-name holo4-35b-a3b \
  --host 127.0.0.1 --port 30000 \
  --context-length 8192
```

Hugging Face / other OpenAI-compatible server: expose `/v1/models` and `/v1/chat/completions`
with the same served model name, image content support, and the Holo4 chat template. If the
server rejects `chat_template_kwargs`, set `OPENSKYDIVE_HOLO4_CHAT_TEMPLATE_KWARGS=0` and set
`enable_thinking=false` as the server default.

Start the gateway (example uses vLLM on port 8000; SGLang uses port 30000):

```bash
python -m openskydive gateway \
  --host 127.0.0.1 --port 8780 \
  --provider holo4 --model holo4-35b-a3b \
  --base-url http://127.0.0.1:8000/v1 \
  --no-stt --preload
```

Check the identity/readiness and try the virtual desktop:

```bash
curl -s http://127.0.0.1:8780/gateway/v1/health
python -m openskydive run --virtual --vision-only \
  --gateway-url 127.0.0.1:8780 --profile step --max-steps 3 --json \
  "Point out the Notes icon"
```

`/gateway/v1/health` exposes an `adapters` array with route, Holo4 model identity/config, and
`readiness.state` (`unverified`, `ready`, `unavailable`). `session.created` also includes `model`
and `readiness` when the selected adapter provides them.

## Limitations and TODOs

- **Weights/serving.** No 35B weights are downloaded or trained here. Serving memory, quantization,
  vLLM/SGLang version compatibility, and throughput/latency remain deployment work. The adapter is
  loopback-only and fails closed on a missing/mismatched `/v1/models` entry or response model.
- **Native audio CrossLink.** The Holo4 chat template has no audio input and the adapter advertises
  no native audio. Future work: add 240 ms PCM slots through the continuous media extension, feed
  them to a CrossLink audio path, and only then advertise `audio`/`incremental_audio`. Until then,
  use keyboard or separate streaming ASR text.
- **MTP3.** The base config declares one MTP block, but no MTP3 speculative decoder is attached.
  `max_actions=3` only parses up to three actions from one normal response; `mtp` is `false` and
  `mtp_layers` is `0`. Future work: attach a trained MTP3 stack/checkpoint and advertise it only
  after end-to-end verification.
- **Confidence head.** Response-level `conf=` / `"confidence"` / `<|conf|>` metadata is validated
  and forwarded (and per-action arrays rejected), but the base checkpoint has no calibrated
  confidence head. Future work: attach and calibrate a response-level head per output length before
  relying on confidence routing; keep `confidence_head=false` until then.
- **High-resolution crop.** The 720p default is a single downscaled image. Optional high-res crop
  is a future opt-in (currently rejected when requested).
- **Other boundaries.** `streaming_actions=false` (parse the full response before proposing),
  `temporal_frames=1` (no previous-frame pair), no in-flight rolling KV control, and no task-keyword
  heuristics. Multi-turn history is encoded as canonical compact_v2 lines; server-side prefix
  caching is left to vLLM/SGLang.
