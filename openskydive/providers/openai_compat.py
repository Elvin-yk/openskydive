"""OpenAI-compatible chat-completions provider (OpenAI, Ollama, vLLM, LM Studio, OpenRouter...)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import aiohttp

from .base import PlanContext, Provider, ProviderError, Usage, _to_int, build_history_text, build_system_prompt, image_data_url
from .sse import iter_sse_data, raise_for_status


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1") or base.endswith("/v1beta") or base.endswith("/api/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _is_local(base_url: str) -> bool:
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


class OpenAICompatProvider(Provider):
    """Set reuse_connections for a task-scoped provider and await aclose at teardown."""

    name = "openai"

    def __init__(
        self, *, model: str, base_url: str = "https://api.openai.com/v1", api_key: str = "",
        timeout: float = 120.0, compact: bool = False, training_prompt: bool = False,
        reuse_connections: bool = False, temperature: float | None = None, max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.base_url = base_url or "https://api.openai.com/v1"
        self.api_key = api_key
        self.timeout = timeout
        self.compact = bool(compact)
        self.training_prompt = bool(training_prompt)
        self.temperature = None if temperature is None else float(temperature)
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self._reuse_connections = reuse_connections
        self._session: aiohttp.ClientSession | None = None
        self._without_stream_options: tuple[str, str] | None = None

    async def aclose(self) -> None:
        session, self._session = self._session, None
        self._without_stream_options = None
        if session is not None:
            await session.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, ctx: PlanContext, *, stream: bool = True, stream_options: bool = True) -> dict[str, Any]:
        aligned = self.compact or self.training_prompt
        text_item = {"type": "text", "text": build_history_text(ctx, compact=self.compact, training=self.training_prompt)}
        images: list[dict[str, Any]] = []
        if ctx.prev_screen is not None:
            images.append({"type": "image_url", "image_url": {"url": image_data_url(ctx.prev_screen), "detail": "high"}})
        images.append({"type": "image_url", "image_url": {"url": image_data_url(ctx.screen), "detail": "high"}})
        audio_b64 = ctx.metadata.get("audio_wav_b64") if isinstance(ctx.metadata, dict) else None
        audio_items: list[dict[str, Any]] = []
        if aligned and isinstance(audio_b64, str) and audio_b64:
            # training/omni_common.build_messages order: images, audio, text.
            audio_items.append({"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}})
        # Training-aligned local models expect images BEFORE the text prompt (see
        # training/omni_common.build_messages); keep that order for local serving.
        user_content: list[dict[str, Any]] = (
            (images + audio_items + [text_item]) if aligned else ([text_item] + images)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": build_system_prompt(ctx, compact=self.compact, training=self.training_prompt)},
                {"role": "user", "content": user_content},
            ],
            "stream": stream,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if stream and stream_options:
            payload["stream_options"] = {"include_usage": True}
        if aligned:
            # Greedy decoding and stop before the model hallucinates a follow-up
            # dialogue turn.
            payload["temperature"] = 0.0 if self.temperature is None else self.temperature
            payload["stop"] = ["\nHuman:", "\nUser:", "\nAssistant:", "\n\n"]
        return payload

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        if not self.api_key and not _is_local(self.base_url):
            raise ProviderError(
                "No API key configured for the OpenAI-compatible provider.",
                hint="Set OPENAI_API_KEY or paste a key in Settings. Local servers (localhost) do not need a key.",
            )
        url = _chat_url(self.base_url)
        endpoint = (url, self.model)
        payload = self._payload(ctx, stream_options=self._without_stream_options != endpoint)
        session = self._session
        if session is None or session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout, sock_connect=20)
            # Reuse only the transport. Cookies must not carry across turns.
            cookies = aiohttp.DummyCookieJar() if self._reuse_connections else None
            session = aiohttp.ClientSession(timeout=timeout, cookie_jar=cookies)
            if self._reuse_connections:
                self._session = session
        retry = False
        try:
            while True:
                async with session.post(url, headers=self._headers(), json=payload) as resp:
                    if resp.status in (400, 422) and "stream_options" in payload:
                        body = await resp.text(errors="replace")
                        if "stream_options" in body or "include_usage" in body:
                            # Retry once with exactly the same screenshots, audio and text.
                            del payload["stream_options"]
                            retry = True
                            continue
                    await raise_for_status(resp, "OpenAI-compatible")
                    received_content = False
                    async for chunk in self._read_response(resp):
                        if retry and not received_content and chunk.strip():
                            received_content = True
                        yield chunk
                    if retry and received_content and self._session is session:
                        self._without_stream_options = endpoint
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Could not reach {url}: {exc}", hint="Check base URL, network and provider status.") from exc
        finally:
            if not self._reuse_connections:
                await session.close()

    async def _read_response(self, resp: aiohttp.ClientResponse) -> AsyncIterator[str]:
        content_type = (resp.content_type or "").lower()
        if "text/event-stream" not in content_type and "application/json" in content_type:
            try:
                data = await resp.json(content_type=None)
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Invalid JSON from provider: {exc}") from exc
            if not isinstance(data, dict):
                raise ProviderError("Invalid JSON from provider: expected an object.")
            async for chunk in self._consume_json_response(data, stream=False):
                yield chunk
            return
        saw_data = False
        async for data in iter_sse_data(resp):
            if not data:
                continue
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            saw_data = True
            if event.get("error"):
                err = event["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ProviderError(f"Provider stream error: {msg}")
            async for chunk in self._consume_json_response(event, stream=True):
                yield chunk
        if not saw_data:
            raise ProviderError("Provider returned an empty stream.")

    async def _consume_json_response(self, event: dict[str, Any], *, stream: bool) -> AsyncIterator[str]:
        if not isinstance(event, dict):
            return
        if event.get("error"):
            err = event["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise ProviderError(f"Provider error: {msg}")
        usage = event.get("usage")
        if usage and isinstance(usage, dict):
            self.last_usage = Usage(
                input_tokens=_to_int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                output_tokens=_to_int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                total_tokens=_to_int(usage.get("total_tokens") or 0),
            )
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict):
            return
        if stream:
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
        else:
            msg = choice.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str) and content:
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    yield part["text"]
                elif isinstance(part, str):
                    yield part

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        """Single-shot text completion (used by the tier-2 safety monitor)."""
        if not self.api_key and not _is_local(self.base_url):
            raise ProviderError("No API key configured for the safety monitor.")
        url = _chat_url(self.base_url)
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
        }
        timeout = aiohttp.ClientTimeout(total=20, sock_connect=8)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, headers=self._headers(), json=payload) as resp:
                    await raise_for_status(resp, "OpenAI-compatible")
                    data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Could not reach {url}: {exc}", hint="Check base URL, network and provider status.") from exc
        except ValueError as exc:
            raise ProviderError(f"Invalid JSON from provider: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError("Safety monitor returned an invalid response.")
        choices = data.get("choices") or []
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError("Safety monitor returned no choices.")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, str) else ""
