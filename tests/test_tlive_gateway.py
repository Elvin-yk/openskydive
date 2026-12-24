"""TLive-Omni gateway adapter capability contracts (no model weights loaded)."""

from openskydive.gateway.adapters import AdapterRegistry
from openskydive.gateway.tlive_omni import TLiveOmniAdapter


def test_tlive_adapter_advertises_continuous_live_vision_without_raw_audio():
    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    caps = adapter.capabilities()
    assert caps.vision and caps.live_vision
    assert not caps.audio and not caps.incremental_audio
    assert caps.temporal_frames == 1
    assert "step" in caps.modes and "realtime" in caps.modes

    registry = AdapterRegistry()
    registry.register(adapter)
    assert registry.resolve(
        mode="realtime", profile="continuous", requirements={"vision": True, "audio": False}
    ) == [adapter]
    assert registry.resolve(
        mode="realtime", profile="continuous", requirements={"vision": True, "audio": True}
    ) == []


def test_tlive_adapter_canonicalizes_model_key_aliases():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket

    class FakeRuntime:
        calibrator = None

        def generate(self, **kwargs):
            return {
                "text": "key win+r",
                "actions": [{"type": "key", "keys": "win+r"}],
                "parse_ok": True,
                "raw_confidence": 55.0,
                "token_ids": [1, 2, 3],
            }

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = FakeRuntime()
        session = await adapter.open(
            SessionConfig(session_id="s_key", mode="realtime", task="Open the Run dialog")
        )
        frame = FramePacket(
            session_id="s_key", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        events = [
            event async for event in session.infer(
                TurnRequest(session_id="s_key", turn_id="t_key", obs_seq=1, step=1, frame=frame)
            )
        ]
        actions = [event for event in events if event.kind == "action"]
        assert len(actions) == 1
        assert actions[0].data["action"] == {"type": "key", "keys": "meta+r"}
        assert any(event.kind == "turn_completed" for event in events)
        await session.close()

    asyncio.run(run())


def test_compact_v2_type_click_fences_and_canonical_keys():
    from openskydive.compact_v2 import parse_compact_plans_v2

    p = parse_compact_plans_v2("type FOO=bar")[0].action
    assert p.type == "type" and p.text == "FOO=bar"

    c = parse_compact_plans_v2("click 100 200 id=btn1")[0].action
    assert c.type == "click" and (c.x, c.y) == (100, 200) and c.label == "id=btn1"

    k = parse_compact_plans_v2("key Ctrl + Shift + S")[0].action
    assert k.keys == "ctrl+shift+s"
    kw = parse_compact_plans_v2("key win+r")[0].action
    assert kw.keys == "meta+r"

    fenced = parse_compact_plans_v2("Here is the next step:\n```text\nclick 50 60 Save\n```\nDone.")
    assert len(fenced) == 1 and fenced[0].action.type == "click" and fenced[0].action.label == "Save"


def test_sanitize_model_action_and_extract_json_object():
    import pytest
    from openskydive.protocol.errors import COORDINATE_OUT_OF_RANGE, ProtocolError
    from openskydive.protocol.client_v2 import extract_json_object, sanitize_model_action

    raw_text = 'Sure!\n```json\n{"type": "click", "x": 500.0, "y": 1003,}\n```'
    assert extract_json_object(raw_text) == '{"type": "click", "x": 500.0, "y": 1003}'

    cleaned = sanitize_model_action({
        "type": "click", "x": -4, "y": 1005.0, "reasoning": "x", "label": None, "extra_ignored": None,
    })
    assert cleaned == {"type": "click", "x": 0, "y": 1000}

    with pytest.raises(ProtocolError) as exc_lo:
        sanitize_model_action({"type": "click", "x": -6, "y": 10})
    assert exc_lo.value.code == COORDINATE_OUT_OF_RANGE
    with pytest.raises(ProtocolError) as exc_hi:
        sanitize_model_action({"type": "click", "x": 10, "y": 1006})
    assert exc_hi.value.code == COORDINATE_OUT_OF_RANGE


def test_desktop_stream_strips_none_optional_fields():
    from openskydive.providers.desktop_stream import validate_desktop_step

    out = validate_desktop_step({"type": "click", "x": 100, "y": 200, "label": None, "text": None}, vision_only=False)
    assert out == {"type": "click", "x": 100, "y": 200}


def test_tlive_forwards_user_messages_and_emits_invalid_action():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import INVALID_ACTION, FramePacket

    seen = {}

    class CapturingRuntime:
        calibrator = None

        def generate(self, **kwargs):
            seen.update(kwargs)
            return {"text": "bad", "actions": [], "parse_ok": False, "parse_error": "oops", "token_ids": [1]}

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = CapturingRuntime()
        session = await adapter.open(SessionConfig(session_id="s_msg", mode="realtime", task="Open app"))
        frame = FramePacket(
            session_id="s_msg", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        events = [
            ev async for ev in session.infer(
                TurnRequest(
                    session_id="s_msg", turn_id="t1", obs_seq=1, step=1, frame=frame,
                    user_messages=["switch to dark mode"],
                )
            )
        ]
        assert seen["user_messages"] == ["switch to dark mode"]
        errs = [ev for ev in events if ev.kind == "error"]
        assert len(errs) == 1 and errs[0].data["code"] == INVALID_ACTION
        await session.close()

    asyncio.run(run())


def test_step_adapter_retries_once_on_invalid_action():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest, _StepAdapterSession
    from openskydive.protocol import INVALID_ACTION, FramePacket
    from openskydive.providers.base import Provider

    class FlakyProvider(Provider):
        name = "flaky"
        streaming = True

        def __init__(self):
            super().__init__()
            self.calls = 0

        async def stream_raw(self, ctx):
            self.calls += 1
            if self.calls == 1:
                yield "not json"
            else:
                yield '{"action": {"type": "done", "text": "recovered"}}'

    class AlwaysBadProvider(Provider):
        name = "always-bad"
        streaming = True

        def __init__(self):
            super().__init__()
            self.calls = 0

        async def stream_raw(self, ctx):
            self.calls += 1
            yield "still not json"

    async def run():
        frame = FramePacket(
            session_id="s_r", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        # Note: use minimal real JPEG bytes so FramePacket.to_pil() succeeds.
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (0, 0, 0)).save(buf, format="JPEG")
        frame = FramePacket(
            session_id="s_r", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=buf.getvalue(),
        )
        flaky = FlakyProvider()
        sess = _StepAdapterSession(SessionConfig(session_id="s_r", mode="step", task="t"), flaky)
        events = [ev async for ev in sess.infer(TurnRequest(session_id="s_r", turn_id="t1", obs_seq=1, step=1, frame=frame))]
        assert flaky.calls == 2
        assert any(ev.kind == "action" and ev.data["action"]["type"] == "done" for ev in events)

        bad = AlwaysBadProvider()
        sess2 = _StepAdapterSession(SessionConfig(session_id="s_r", mode="step", task="t"), bad)
        events2 = [ev async for ev in sess2.infer(TurnRequest(session_id="s_r", turn_id="t2", obs_seq=1, step=1, frame=frame))]
        assert bad.calls == 2
        errs = [ev for ev in events2 if ev.kind == "error"]
        assert len(errs) == 1 and errs[0].data["code"] == INVALID_ACTION

    asyncio.run(run())


def test_tlive_adapter_options_wired_without_env_mutation(monkeypatch):
    import os
    from openskydive.config import Settings
    from openskydive.gateway.adapters import GatewayAdapterOptions, build_default_registry

    for key in (
        "OPENSKYDIVE_TLIVE_CHECKPOINT",
        "OPENSKYDIVE_TLIVE_4BIT",
        "OPENSKYDIVE_TLIVE_MAX_PIXELS",
        "OPENSKYDIVE_TLIVE_MAX_NEW_TOKENS",
        "OPENSKYDIVE_OMNI_ADAPTER",
        "OPENSKYDIVE_OMNI_4BIT",
        "OPENSKYDIVE_OMNI_MAX_PIXELS",
    ):
        monkeypatch.delenv(key, raising=False)
    env_before = dict(os.environ)

    settings = Settings(provider="tlive-omni", model="dummy-tlive")
    opts = GatewayAdapterOptions(
        adapter="C:/models/ckpt",
        load_4bit=False,
        image_max_pixels=1280 * 720,
        max_new_tokens=64,
    )
    registry = build_default_registry(settings, options=opts)
    assert len(registry.adapters) == 1
    adapter = registry.adapters[0]
    assert adapter.route == "tlive-omni"
    assert adapter._runtime.checkpoint_dir == "C:/models/ckpt"
    assert adapter._runtime.load_in_4bit is False
    assert adapter._runtime.image_max_pixels == 1280 * 720
    assert adapter._runtime.max_new_tokens == 64
    assert dict(os.environ) == env_before


def test_run_gateway_skips_vllm_l2_banner_without_l2_adapter(monkeypatch, capsys):
    import asyncio
    from openskydive import cli
    from openskydive.config import Settings

    class FakeSite:
        def __init__(self, runner, host, port):
            pass

        async def start(self):
            pass

    class FakeRunner:
        def __init__(self, app):
            pass

        async def setup(self):
            pass

        async def cleanup(self):
            pass

    class FakeEvent:
        async def wait(self):
            raise asyncio.CancelledError()

    import aiohttp.web as web
    monkeypatch.setattr(web, "AppRunner", FakeRunner)
    monkeypatch.setattr(web, "TCPSite", FakeSite)
    monkeypatch.setattr(asyncio, "Event", FakeEvent)
    monkeypatch.setattr(cli, "load_settings", lambda: Settings(provider="mock", l2_base_url="http://127.0.0.1:9999/v1"))
    monkeypatch.setattr("openskydive.gateway.create_gateway_app", lambda *a, **kw: object())

    parser = cli.build_parser()
    args = parser.parse_args(["gateway", "--provider", "tlive-omni", "--model", "dummy", "--no-stt", "--adapter", "ckpt", "--no-4bit", "--image-max-pixels", "921600"])
    import os
    env_before = dict(os.environ)
    rc = asyncio.run(cli._run_gateway(args))
    assert rc == 0
    out = capsys.readouterr().out
    assert "vllm l2 url" not in out
    assert dict(os.environ) == env_before


def test_tlive_adapter_forwards_client_platform_and_prompt_os_line():
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket
    from training.train_omni_v2 import build_prompt_text, normalize_os_label

    assert normalize_os_label("win32") == "Windows"
    assert normalize_os_label("windows") == "Windows"
    assert normalize_os_label("darwin") == "macOS"
    assert normalize_os_label("Ubuntu") == "Linux"
    assert normalize_os_label(None) is None

    prompt_no_os = build_prompt_text({"task": "Click OK", "screen_size": [1920, 1080]}, output_format="compact")
    assert "\nOS:" not in prompt_no_os
    prompt_win = build_prompt_text({"task": "打开记事本", "os": "win32", "screen_size": [1920, 1080]}, output_format="compact")
    assert "\nOS: Windows.\n" in prompt_win
    prompt_mac = build_prompt_text({"task": "Open Notes", "os": "darwin", "screen_size": [1440, 900]}, output_format="compact")
    assert "\nOS: macOS.\n" in prompt_mac

    seen: dict[str, object] = {}

    class CapturingRuntime:
        calibrator = None

        def generate(self, **kwargs):
            seen.update(kwargs)
            return {
                "text": "key meta+space",
                "actions": [{"type": "key", "keys": "meta+space"}],
                "parse_ok": True,
                "raw_confidence": 80.0,
                "token_ids": [1, 2],
            }

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = CapturingRuntime()
        session = await adapter.open(
            SessionConfig(
                session_id="s_os",
                mode="realtime",
                task="Open Notes",
                metadata={"client_platform": "darwin"},
            )
        )
        frame = FramePacket(
            session_id="s_os", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=1440, screen_height=900, data=b"jpeg",
        )
        _ = [
            event async for event in session.infer(
                TurnRequest(session_id="s_os", turn_id="t_os", obs_seq=1, step=1, frame=frame)
            )
        ]
        await session.close()

    asyncio.run(run())
    assert seen.get("os_platform") == "darwin"


def _run_tlive(result, metadata=None):
    import asyncio
    from openskydive.gateway.adapters import SessionConfig, TurnRequest
    from openskydive.protocol import FramePacket

    async def run():
        adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
        adapter._runtime = type("FakeRuntime", (), {"calibrator": None, "generate": lambda self, **kw: result})()
        session = await adapter.open(
            SessionConfig(session_id="s_tlive", mode="realtime", task="t", metadata=metadata or {})
        )
        frame = FramePacket(
            session_id="s_tlive", frame_seq=1, capture_ts_ms=1, mime="image/jpeg",
            width=64, height=36, screen_width=640, screen_height=360, data=b"jpeg",
        )
        try:
            return [
                event async for event in session.infer(
                    TurnRequest(session_id="s_tlive", turn_id="t1", obs_seq=1, step=1, frame=frame)
                )
            ]
        finally:
            await session.close()

    return asyncio.run(run())


def test_tlive_adapter_advertises_all_implemented_v3_actions():
    from openskydive.protocol.actions_v3 import CANONICAL_ACTION_TYPES

    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    assert adapter.capabilities().actions == CANONICAL_ACTION_TYPES


def test_tlive_adapter_enforces_profile_and_confidence_metadata():
    from openskydive.protocol.client_v2 import build_profile

    base = {
        "text": "key win+r",
        "actions": [{"type": "key", "keys": "win+r"}],
        "parse_ok": True,
        "raw_confidence": 55.0,
        "token_ids": [1],
    }
    events = _run_tlive({**base, "raw_confidence": float("nan")})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "invalid_confidence"

    restricted = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["click"], confidence=True, max_actions=3,
    )
    events = _run_tlive(base, metadata={"model_profile": restricted})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "unsupported_action"

    two_actions = {**base, "actions": [{"type": "key", "keys": "win+r"}, {"type": "done"}]}
    limit_one = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["key", "done"], confidence=True, max_actions=1,
    )
    events = _run_tlive(two_actions, metadata={"model_profile": limit_one})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "too_many_actions"

    no_conf = build_profile(
        format="compact", coord_space="norm1000",
        supported_action_types=["key"], confidence=False, max_actions=3,
    )
    events = _run_tlive({**base, "raw_confidence": 80.0}, metadata={"model_profile": no_conf})
    assert [e.kind for e in events] == ["error"]
    assert events[0].data["code"] == "malformed_output"

    events = _run_tlive(
        {**base, "actions": [{"type": "key_down", "keys": "win"}], "text": "key_down win"},
        metadata={"model_profile": build_profile(
            format="compact", coord_space="norm1000",
            supported_action_types=["key_down"], confidence=True, max_actions=3,
        )},
    )
    actions = [e.data["action"] for e in events if e.kind == "action"]
    assert actions == [{"type": "key_down", "keys": "meta"}]

    events = _run_tlive(
        {**base, "actions": [{"type": "key", "keys": "win+r"}, {"type": "done"}]},
        metadata={"model_profile": build_profile(
            format="compact", coord_space="norm1000",
            supported_action_types=["key", "done"], confidence=True, max_actions=3,
        )},
    )
    action_events = [e for e in events if e.kind == "action"]
    assert [e.data["action"] for e in action_events] == [
        {"type": "key", "keys": "meta+r"},
    ]
    assert action_events[0].data["response_action_count"] == 2
    completed = [e for e in events if e.kind == "turn_completed"][0]
    assert completed.data["action_count"] == 1


def test_tlive_adapter_rejects_non_compact_profile_at_open():
    import pytest
    from openskydive.gateway.adapters import SessionConfig
    from openskydive.protocol import ProtocolError
    from openskydive.protocol.client_v2 import build_profile

    adapter = TLiveOmniAdapter(model_id="dummy-local-model", checkpoint_dir=None, load_in_4bit=False)
    profile = build_profile(
        format="json", coord_space="norm1000",
        supported_action_types=["click"], confidence=True, max_actions=3,
    )
    with pytest.raises(ProtocolError) as failure:
        import asyncio
        asyncio.run(adapter.open(SessionConfig(
            session_id="s", mode="realtime", task="t", metadata={"model_profile": profile},
        )))
    assert failure.value.code == "unsupported_profile"
