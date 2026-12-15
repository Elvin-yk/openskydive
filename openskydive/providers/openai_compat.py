"""OpenAI-compatible chat-completions provider (OpenAI, Ollama, vLLM, LM Studio, OpenRouter...)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import aiohttp

from ..config import normalize_reasoning_effort, normalize_thinking_mode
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


def _extract_reasoning_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("thinking") or item.get("text") or item.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    if isinstance(value, dict):
        txt = value.get("thinking") or value.get("text") or value.get("content")
        return txt if isinstance(txt, str) else ""
    return ""


class OpenAICompatProvider(Provider):
    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout: float = 120.0,
        compact: bool = False,
        training_prompt: bool = False,
        reasoning_effort: str = "",
        thinking: str = "",
    ) -> None:
        super().__init__()
        self.model = model
        self.base_url = base_url or "https://api.openai.com/v1"
        self.api_key = api_key
        self.timeout = timeout
        self.compact = bool(compact)
        self.training_prompt = bool(training_prompt)
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self.thinking = normalize_thinking_mode(thinking)
        self.last_reasoning: str = ""
        self.last_finish_reason: str = ""

    def _apply_thinking_options(self, payload: dict[str, Any]) -> None:
        """Attach optional reasoning/thinking controls (e.g. Bailian DeepSeek Flash).

        When thinking is explicitly disabled, omit reasoning_effort to avoid
        conflicting upstream parameters.
        """
        if self.thinking == "disabled":
            payload["thinking"] = {"type": "disabled"}
            return
        if self.thinking == "enabled":
            payload["thinking"] = {"type": "enabled"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, ctx: PlanContext, *, stream: bool = True, stream_options: bool = True) -> dict[str, Any]:
        # Strictly bounded 1-2 frame window (current + optional previous frame);
        # never accumulates image history, staying well below Bailian's 250-image cap.
        aligned = self.compact or self.training_prompt
        text_item = {"type": "text", "text": build_history_text(ctx, compact=self.compact, training=self.training_prompt)}
        images: list[dict[str, Any]] = []
        if ctx.prev_screen is not None:
            images.append({"type": "image_url", "image_url": {"url": image_data_url(ctx.prev_screen), "detail": "high"}})
        images.append({"type": "image_url", "image_url": {"url": image_data_url(ctx.screen), "detail": "high"}})
        # Training-aligned local models expect images BEFORE the text prompt (see
        # training/omni_common.build_messages); keep that order for local serving.
        user_content: list[dict[str, Any]] = (images + [text_item]) if aligned else ([text_item] + images)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": build_system_prompt(ctx, compact=self.compact, training=self.training_prompt)},
                {"role": "user", "content": user_content},
            ],
            "stream": stream,
        }
        if stream and stream_options:
            payload["stream_options"] = {"include_usage": True}
        self._apply_thinking_options(payload)
        if aligned:
            # Greedy decoding and stop before the model hallucinates a follow-up
            # dialogue turn.
            payload["temperature"] = 0.0
            payload["stop"] = ["\nHuman:", "\nUser:", "\nAssistant:", "\n\n"]
        return payload

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        self.last_reasoning = ""
        self.last_finish_reason = ""
        if not self.api_key and not _is_local(self.base_url):
            raise ProviderError(
                "No API key configured for the OpenAI-compatible provider.",
                hint="Set OPENAI_API_KEY or paste a key in Settings. Local servers (localhost) do not need a key.",
            )
        url = _chat_url(self.base_url)
        timeout = aiohttp.ClientTimeout(total=self.timeout, sock_connect=20)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
                async for chunk in self._post(session, url, ctx):
                    yield chunk
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Could not reach {url}: {exc}", hint="Check base URL, network and provider status.") from exc

    async def _post(self, session: aiohttp.ClientSession, url: str, ctx: PlanContext) -> AsyncIterator[str]:
        async with session.post(url, headers=self._headers(), json=self._payload(ctx)) as resp:
            if resp.status >= 400 and resp.status in (400, 422):
                body = await resp.text()
                # Some compatible servers reject stream_options; retry without it.
                if "stream_options" in body or "include_usage" in body:
                    async with session.post(url, headers=self._headers(), json=self._payload(ctx, stream_options=False)) as retry:
                        await raise_for_status(retry, "OpenAI-compatible")
                        async for chunk in self._read_response(retry):
                            yield chunk
                    return
                await raise_for_status(resp, "OpenAI-compatible")
            await raise_for_status(resp, "OpenAI-compatible")
            async for chunk in self._read_response(resp):
                yield chunk

    async def _read_response(self, resp: aiohttp.ClientResponse) -> AsyncIterator[str]:
        content_type = (resp.content_type or "").lower()
        if "text/event-stream" not in content_type and "application/json" in content_type:
            try:
                data = await resp.json(content_type=None)
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Invalid JSON from provider: {exc}") from exc
            if not isinstance(data, dict):
                raise ProviderError("Invalid JSON from provider: expected an object.")
            yielded = False
            async for chunk in self._consume_json_response(data, stream=False):
                yielded = True
                yield chunk
            if not yielded and self.last_reasoning:
                raise ProviderError(
                    f"Provider returned reasoning_content without final content (finish_reason={self.last_finish_reason or 'unknown'}): {self.last_reasoning[:160]!r}",
                    hint="Try setting reasoning_effort='low' or thinking='disabled' so the model emits the final action.",
                )
            return
        saw_data = False
        yielded = False
        async for data in iter_sse_data(resp):
            if not data:
                continue
            if data == "[DONE]":
                break
            events_to_process: list[dict[str, Any]] = []
            try:
                event = json.loads(data)
                if isinstance(event, dict):
                    events_to_process.append(event)
            except ValueError:
                # Tolerate upstream proxies that omit blank lines between SSE data frames.
                if "\n" in data:
                    for subline in data.splitlines():
                        sub = subline.strip()
                        if not sub or sub == "[DONE]":
                            continue
                        try:
                            parsed = json.loads(sub)
                        except ValueError:
                            continue
                        if isinstance(parsed, dict):
                            events_to_process.append(parsed)
            for event in events_to_process:
                saw_data = True
                if event.get("error"):
                    err = event["error"]
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    raise ProviderError(f"Provider stream error: {msg}")
                async for chunk in self._consume_json_response(event, stream=True):
                    yielded = True
                    yield chunk
        if not saw_data:
            raise ProviderError("Provider returned an empty stream.")
        if not yielded and self.last_reasoning:
            raise ProviderError(
                f"Provider returned reasoning_content without final content (finish_reason={self.last_finish_reason or 'unknown'}): {self.last_reasoning[:160]!r}",
                hint="Try setting reasoning_effort='low' or thinking='disabled' so the model emits the final action.",
            )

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
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish:
            self.last_finish_reason = finish
        container = choice.get("delta") if stream else choice.get("message")
        if not isinstance(container, dict):
            return
        reasoning = _extract_reasoning_text(container.get("reasoning_content")) or _extract_reasoning_text(
            container.get("reasoning")
        )
        if reasoning:
            self.last_reasoning += reasoning
        content = container.get("content")
        if isinstance(content, str) and content:
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type") or "").strip().lower()
                    if ptype in {"thinking", "reasoning"}:
                        r_txt = part.get("thinking") or part.get("text") or ""
                        if isinstance(r_txt, str) and r_txt:
                            self.last_reasoning += r_txt
                        continue
                    if isinstance(part.get("text"), str) and part["text"]:
                        yield part["text"]
                elif isinstance(part, str) and part:
                    yield part

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        """Single-shot text completion (used by the tier-2 safety monitor)."""
        self.last_reasoning = ""
        self.last_finish_reason = ""
        if not self.api_key and not _is_local(self.base_url):
            raise ProviderError("No API key configured for the safety monitor.")
        url = _chat_url(self.base_url)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
        }
        self._apply_thinking_options(payload)
        timeout = aiohttp.ClientTimeout(total=20, sock_connect=8)
        try:
            async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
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
        finish = choices[0].get("finish_reason")
        if isinstance(finish, str) and finish:
            self.last_finish_reason = finish
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return ""
        reasoning = _extract_reasoning_text(message.get("reasoning_content")) or _extract_reasoning_text(
            message.get("reasoning")
        )
        if reasoning:
            self.last_reasoning = reasoning
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type") or "").strip().lower()
                    if ptype in {"thinking", "reasoning"}:
                        continue
                    if isinstance(part.get("text"), str):
                        parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
            return "".join(parts)
        return ""
