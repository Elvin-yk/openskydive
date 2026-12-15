"""Exercise local Holo routing and its JSON decoder without model dependencies."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.grounding import GroundingRefiner
from openskydive.holo_grounding import (
    HoloLocator, _CoordinateTokens, _Graph, _cache_argument, _generation_end_ids, location_prompt, parse_location,
)


class CharTokens:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_holo_constrained_digits_match_the_native_point_format():
    tokens = _CoordinateTokens(CharTokens())
    for x in (0, 1, 10, 51, 99, 100, 101, 543, 999, 1000):
        for y in (0, 18, 100, 999, 1000):
            raw = json.dumps({"x": x, "y": y}, separators=(",", ":"))
            received = []

            def step(token):
                received.append(chr(token))
                assert raw.startswith("".join(received))
                target = ord(raw[len(received)])
                return SimpleNamespace(tolist=lambda: [int(t == target) for t in tokens.vocab])

            expected = (x, y) if max(x, y) < 1000 else None
            assert tokens.decode(step) == parse_location(raw) == expected

    def invalid(token):
        return SimpleNamespace(tolist=lambda: [float("nan")] * len(tokens.vocab))

    with pytest.raises(ValueError, match="non-finite"):
        tokens.decode(invalid)
    for raw in ('{"x":true,"y":7}', '{"x":1,"x":1,"y":2}', '{"x":7,"y":-1}', '[1,2]', 'not JSON'):
        assert parse_location(raw) is None
    prompt = location_prompt("the Save button")
    assert "1000" in prompt and prompt.endswith("the Save button")


def test_generation_stops_at_both_checkpoint_and_chat_end_tokens():
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
    tok = SimpleNamespace(eos_token_id=248046)
    assert _generation_end_ids(model, tok) == [248044, 248046]
    model.generation_config.eos_token_id = [248044, 248046]
    assert _generation_end_ids(model, tok) == [248044, 248046]
    assert parse_location('{"x":1,"y":2}\nextra output') is None


@pytest.mark.parametrize("version, field", [("5.17.0", "past_key_values"), ("5.24.1", "cache")])
def test_graph_restores_current_request_offset_on_each_cache_layout(version, field):
    assert _cache_argument(version, "2.14.0+cu130") == field
    assert _cache_argument(version, "2.13.0") is None
    assert _cache_argument("5.25.0", "2.14.0") is None
    # Empty layer lists exercise the cache layout and position restore without a GPU.
    graph = object.__new__(_Graph)
    graph.cache_arg = field
    graph.cache = SimpleNamespace(layers=[])
    graph.kinds = []
    graph.limit = 1600
    graph.core = SimpleNamespace()
    positions, deltas = [], []
    graph.offset = SimpleNamespace(fill_=positions.append)
    graph.delta = SimpleNamespace(copy_=deltas.append)
    for length, delta in [(1001, -711), (700, -527), (1001, -711)]:
        prefill = SimpleNamespace(**{field: SimpleNamespace(layers=[])})
        source = graph.core if version == "5.24.1" else prefill
        source.rope_deltas = SimpleNamespace(reshape=lambda dim, value=delta: value)
        graph._restore(prefill, length)
    assert positions == [1001, 700, 1001]
    assert deltas == [-711, -527, -711]


def test_local_locator_busy_or_invalid_inputs_do_not_load_a_model(tmp_path):
    locator = HoloLocator(str(tmp_path))
    image = Image.new("RGB", (100, 80))
    assert locator.locate(image, "") is None
    assert locator.locate(image, "x" * 1025) is None
    with locator._lock:
        assert locator.locate(image, "Save") is None
    with pytest.raises(ValueError, match="local Holo"):
        locator.locate(image, "Save")
    assert not locator._lock.locked()


def test_local_holo_refines_full_frame_and_crop_without_http(monkeypatch):
    calls = []

    def locate(self, image, target):
        calls.append((image.size, target))
        return (916, 17)

    def fail(*args, **kwargs):
        pytest.fail("local images must not be serialized to HTTP")

    monkeypatch.setattr(HoloLocator, "locate", locate)
    monkeypatch.setattr("openskydive.grounding._encode_png_b64", fail)
    action = Action(type="double_click", x=10, y=11, label="minimize")
    screen = Image.new("RGB", (1280, 675))
    options = dict(screen=screen, screen_size=screen.size)

    async def run():
        ref = GroundingRefiner(base_url="local://holo", model="mock", zoom_crop=False)
        assert ref.has_visual_grounder and not ref.has_remote_grounder
        result = await ref.refine(action, **options)
        assert result.action.type == action.type
        assert result.refined_xy == (1172, 11)
        assert calls == [(screen.size, "minimize")]
        ref.zoom_crop = True
        result = await ref.refine(action, **options)
        assert result.crop_box == (0, 0, 576, 360)
        assert result.refined_xy == (527, 6)
        assert calls[-1] == ((576, 360), "minimize")
        current = list(calls)
        anchor = {"elements": [{"name": "minimize", "x": 10, "y": 11}]}
        assert not (await ref.refine(action, **options, runtime_metadata=anchor)).refined
        assert not (await ref.refine(Action(type="click", x=1, y=2, label="ui element"), **options)).refined
        assert calls == current
        await ref.aclose()
        assert ref._holo is None

    asyncio.run(run())


def test_unavailable_local_holo_preserves_planner_action(tmp_path):
    ref = GroundingRefiner(base_url="local://holo", model=str(tmp_path), anchor_enabled=False)
    action = Action(type="click", x=2, y=3, label="Save")
    image = Image.new("RGB", (10, 8))
    result = asyncio.run(ref.refine(action, screen=image, screen_size=image.size))
    assert result.action is action and not result.refined
    assert ref._session is None


def test_only_a_first_explicit_click_can_supply_the_missing_local_holo_label(monkeypatch):
    image = Image.new("RGB", (400, 200))
    queries = []

    async def query(self, screen, label):
        queries.append(label)
        return 750, 250

    monkeypatch.setattr(GroundingRefiner, "_query_grounder", query)
    local = GroundingRefiner(base_url="local://holo", model="mock", zoom_crop=False)
    remote = GroundingRefiner(base_url="http://localhost:9000", model="mock")
    options = dict(screen=image, screen_size=image.size)
    action = Action(type="click", x=8, y=6, label="ui element")

    async def run():
        for task in (
            "", "Save", "click the button", "Click 23 56", "Click one, then click two",
            "click A and B", "click only if visible", "click A\npress return",
            "点击保存然后退出", "双击文件名", "点击右键", "点击按钮再点结束", "点击按钮", "Click 10x300",
        ):
            assert (await local.refine(action, **options, first_click_task=task)).action is action
        for kind in ("right_click", "double_click", "annotate", "scroll"):
            other = Action(type=kind, x=8, y=6)
            assert (await local.refine(other, **options, first_click_task="Click Save")).action is other
        assert (await remote.refine(action, **options, first_click_task="Click Save")).action is action
        assert not queries
        for task, label in (("Click the Save icon.", "the Save icon"), ("请点击保存按钮。", "保存按钮")):
            result = await local.refine(action, **options, first_click_task=task)
            assert result.refined and result.refined_xy == (300, 50)
            assert result.action.label == label == queries[-1]
        assert len(queries) == 2
        named = Action(type="click", x=8, y=6, label="Open")
        assert (await local.refine(named, **options, first_click_task="Click Save")).action.label == "Open"
        assert queries[-1] == "Open"

    asyncio.run(run())
