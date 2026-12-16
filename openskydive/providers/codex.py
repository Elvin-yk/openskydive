"""One read-only Codex CLI invocation per observation, using the CLI's own login."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import AsyncIterator

from .base import (
    PlanContext, Provider, ProviderError, Usage, _to_int, build_history_text,
    model_frame_size_for_context, prepare_screen_jpeg,
)
from .desktop_stream import DesktopCall
from .openai_compat import _build_tool_system_prompt, _convert_tool_steps_to_pixels


_HINT = "Install a recent Codex CLI, run codex login and check codex login status."
_DISABLE = (
    "shell_tool", "unified_exec", "apps", "plugins", "computer_use",
    "browser_use", "hooks", "image_generation", "multi_agent",
)


def _prompt(ctx: PlanContext) -> str:
    actions = [
        "click/double_click/right_click/move: x, y, label",
        "drag: x, y, to_x, to_y, label", "scroll: amount (positive down), x, y",
        "key: keys (a single chord)", "type/ask/done: text", "wait: duration_ms",
        "annotate: x, y, shape, text",
    ]
    if not ctx.vision_only:
        actions.append("open_app: text (application name, folder or URL)")
    lines = [
        _build_tool_system_prompt(ctx, cli=True),
        'Format: {"steps":[{"type":"click","x":500,"y":500,"label":"Example"}]}. No markdown.',
        "Use only the fields for each action. " + ". ".join(actions) + ".",
    ]
    if ctx.prev_screen is not None:
        lines.append("Images in order: previous screen, then current screen.")
    if not ctx.vision_only and ctx.metadata.get("active_window"):
        lines.append(f"Active window: {ctx.metadata['active_window']}")
    lines.append(build_history_text(ctx))
    return "\n".join(lines)


def _read_result(raw: bytes) -> tuple[str, Usage]:
    """Only the completed turn's final answer can propose input. Ignore progress and logs."""
    answer = ""
    usage = None
    for line in raw.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.failed":
            raise ProviderError("Codex could not finish the turn.", hint=_HINT)
        if kind == "item.completed" and isinstance(event.get("item"), dict):
            item = event["item"]
            if item.get("type") == "agent_message" and item.get("phase") in (None, "final_answer"):
                answer = item.get("text")
        if kind == "turn.completed":
            stats = event.get("usage") or {}
            if not isinstance(stats, dict):
                raise ProviderError("Invalid usage report from Codex.")
            usage = Usage(input_tokens=_to_int(stats.get("input_tokens")), output_tokens=_to_int(stats.get("output_tokens")))
            usage.total_tokens = usage.input_tokens + usage.output_tokens
            break
    if usage is None or not isinstance(answer, str) or not answer.strip():
        raise ProviderError("Codex returned no completed action plan.", hint=_HINT)
    return answer.strip(), usage


class CodexProvider(Provider):
    name = "codex"
    verify_actions = True

    def __init__(self, *, model: str = "", timeout: float = 90.0) -> None:
        super().__init__()
        self.model = model.strip()
        self.timeout = timeout

    async def _run(self, directory: Path, images: list[str], prompt: str) -> bytes:
        cli = shutil.which("codex")
        if not cli:
            raise ProviderError("Codex CLI was not found on PATH.", hint=_HINT)
        if self.model and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", self.model):
            raise ProviderError("Invalid Codex model ID.")
        # Keep the prompt on stdin. Do not load project instructions, configured
        # plugins or HTTP credentials saved for another OpenSkydive provider.
        args = [
            cli, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--json", "-c", 'web_search="disabled"',
            "-c", 'model_reasoning_effort="low"',
            # Use the built-in OpenAI auth and endpoint selection over HTTPS.
            # A failed WebSocket handshake can otherwise stall every invocation.
            "-c", 'model_provider="openskydive"',
            "-c", 'model_providers.openskydive={name="OpenAI",wire_api="responses",'
                  'requires_openai_auth=true,supports_websockets=false}',
        ]
        for feature in _DISABLE:
            args.extend(["--disable", feature])
        if self.model:
            args.extend(["--model", self.model])
        for image in images:
            args.extend(["--image", image])
        env = os.environ.copy()
        for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
            env.pop(name, None)
        try:
            proc = await asyncio.create_subprocess_exec(
                *args, "-", cwd=directory, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as exc:
            raise ProviderError("Could not start Codex CLI.", hint=_HINT) from exc
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(prompt.encode("utf-8")), self.timeout)
        except asyncio.TimeoutError as exc:
            raise ProviderError("Codex timed out. Check your connection and retry.") from exc
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
        if proc.returncode:
            raise ProviderError(f"Codex CLI failed (exit {proc.returncode}).", hint=_HINT)
        return stdout

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        with tempfile.TemporaryDirectory(prefix="openskydive-codex-") as tmp:
            directory = Path(tmp)
            images = []
            for name, frame in (("previous.jpg", ctx.prev_screen), ("current.jpg", ctx.screen)):
                if frame is not None:
                    (directory / name).write_bytes(prepare_screen_jpeg(frame, quality=82))
                    images.append(name)
            raw = await self._run(directory, images, _prompt(ctx))
        answer, self.last_usage = _read_result(raw)
        call = DesktopCall(vision_only=ctx.vision_only)
        steps = call.feed([{"function": {"name": "desktop", "arguments": answer}}], final=True)
        actions = _convert_tool_steps_to_pixels(steps, model_frame_size_for_context(ctx))
        payload = {"action": actions[0]} if len(actions) == 1 else {"actions": actions}
        yield json.dumps({**payload, "message": call.message}, ensure_ascii=False)
