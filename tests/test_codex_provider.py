"""Exercise Codex integration without credentials, a real subprocess or desktop access."""

import asyncio
import json

from PIL import Image
import pytest

from openskydive.config import Settings
from openskydive.providers import codex
from openskydive.providers.base import PlanContext, ProviderError
from openskydive.providers.factory import create_provider


def _ctx(*, vision=False):
    return PlanContext(
        "在地址栏输入 2048，不要回车", 2, Image.new("RGB", (3840, 2160)), (3840, 2160),
        metadata={"vision_only": vision, "active_window": "Private title"},
        history=[{"step": 1, "action": {"type": "key"}, "describe": "ctrl+l", "ok": True}],
        corrections=["Only type once."],
    )


def _output(answer):
    events = [
        {"type": "item.completed", "item": {"type": "agent_message", "phase": "commentary", "text": "Planning"}},
        {"type": "item.completed", "item": {"type": "agent_message", "phase": "final_answer", "text": answer}},
        {"type": "turn.completed", "usage": {"input_tokens": 13, "output_tokens": 8}},
    ]
    return b"\n".join(json.dumps(event).encode() for event in events)


async def _collect(provider, ctx):
    return [json.loads(chunk) async for chunk in provider.stream_raw(ctx)]


def test_codex_isolated_invocation_and_single_coordinate_conversion(monkeypatch):
    settings = Settings(provider="codex", model="vision-model", l2_base_url="http://unused.invalid", tier_mode="L2")
    provider = create_provider(settings)
    assert isinstance(provider, codex.CodexProvider)
    monkeypatch.setattr(codex.shutil, "which", lambda _: "/bin/codex")
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-secret")
    seen = []

    class Fake:
        returncode = 0

        async def communicate(self, prompt):
            assert "在地址栏输入 2048" in prompt.decode()
            assert b"Private title" not in prompt
            assert b"Only type once." in prompt and b"ctrl+l" in prompt
            return _output('{"steps":[{"type":"click","x":500,"y":500,"label":"Search"}]}'), None

    async def fake_create(*args, cwd, env, **kwargs):
        seen.append(cwd)
        assert "OPENAI_API_KEY" not in env
        assert "--ephemeral" in args and "--ignore-user-config" in args
        assert "computer_use" in args and "shell_tool" in args
        assert args[args.index("--sandbox") + 1] == "read-only"
        assert args[args.index("--model") + 1] == "vision-model"
        assert args[-1] == "-" and not any("2048" in s for s in args)
        assert sorted(p.name for p in cwd.iterdir()) == ["current.jpg"]
        with Image.open(cwd / "current.jpg") as im:
            assert im.size == (1280, 720)
        return Fake()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create)
    action = asyncio.run(provider.plan(_ctx(vision=True))).action
    assert (action.x, action.y) == (1920, 1080)
    assert provider.last_usage.total_tokens == 21
    assert len(seen) == 1 and not seen[0].exists()


@pytest.mark.parametrize("raw", [
    b'{"type":"turn.failed"}',
    b'{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}',
    b'{"type":"turn.completed"}',
    _output("Sure, I will do that."),
    _output('{"steps":[{"type":"open_app","text":"notes"}]}'),
    _output('{"steps":[{"type":"type","text":"x"},{"type":"key","keys":"enter"}]}'),
    _output('{"steps":[{"type":"click","x":9000,"y":4}]}'),
])
def test_incomplete_unsafe_or_invalid_codex_turn_never_acts(monkeypatch, raw):
    async def scripted(*args):
        return raw

    provider = codex.CodexProvider()
    monkeypatch.setattr(provider, "_run", scripted)
    with pytest.raises(ProviderError):
        asyncio.run(_collect(provider, _ctx(vision=True)))


@pytest.mark.parametrize("cancel", [True, False])
def test_codex_interruption_reaps_child_and_removes_images(monkeypatch, cancel):
    class Blocked:
        returncode = None
        waited = False

        async def communicate(self, prompt):
            self.started.set()
            await asyncio.Event().wait()

        def kill(self):
            self.returncode = -1

        async def wait(self):
            self.waited = True

    child = Blocked()

    async def create(*args, cwd, **kwargs):
        child.path = cwd
        return child

    async def run():
        child.started = asyncio.Event()
        ctx = _ctx()
        ctx.prev_screen = ctx.screen
        task = asyncio.create_task(_collect(codex.CodexProvider(timeout=10 if cancel else 0.025), ctx))
        await asyncio.wait_for(child.started.wait(), 3)
        assert (child.path / "previous.jpg").exists()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else ProviderError):
            await task
        assert child.returncode == -1 and child.waited and not child.path.exists()

    monkeypatch.setattr(codex.shutil, "which", lambda _: "codex")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    asyncio.run(run())
