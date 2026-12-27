import pytest

from openskydive.action_codec_v2 import (
    ACTION_TOKENS_V2,
    bin_x,
    coord_token,
    decode_action_v2,
    decode_chunk_v2,
    encode_action_v2,
    encode_chunk_v2,
    parse_coord_token,
    parse_confidence_tokens,
    confidence_tokens,
    special_tokens_v2,
    unbinary,
)
from openskydive.actions import Action, ActionError


def test_coordinate_binning_roundtrip():
    assert bin_x(0, 1280) == 0
    assert bin_x(1279, 1280) == 1000
    assert parse_coord_token("<|x_076|>") == ("x", 76)
    assert parse_coord_token("not-a-token") is None
    assert parse_coord_token("<|x_1000|>") == ("x", 1000)
    assert parse_coord_token("<|y_1000|>") == ("y", 1000)
    assert parse_coord_token("<|x_1001|>") is None
    for x in [0, 1, 76, 123, 639, 1000, 1279]:
        b = bin_x(x, 1280)
        x2 = unbinary(b, 1280)
        assert abs(x2 - x) <= 1
    for bad in (-10, 1280):
        with pytest.raises(ValueError):
            bin_x(bad, 1280)
    with pytest.raises(ActionError):
        coord_token("x", 1001)
    action = Action(type="drag", x=0, y=799, to_x=1279, to_y=0)
    tokens = encode_action_v2(action, 1280, 800)
    assert tokens[1:5] == ["<|x_000|>", "<|y_1000|>", "<|x_1000|>", "<|y_000|>"]
    assert decode_action_v2(tokens, 1280, 800) == action


@pytest.mark.parametrize(
    "action",
    [
        Action(type="open_app", text="Google Chrome"),
        Action(type="click", x=76, y=124, label="Notes app icon"),
        Action(type="double_click", x=10, y=20, label="Open"),
        Action(type="right_click", x=1250, y=790, label="Menu"),
        Action(type="move", x=512, y=384),
        Action(type="drag", x=10, y=20, to_x=300, to_y=400),
        Action(type="scroll", amount=-4),
        Action(type="scroll", amount=5, axis="horizontal", fingers=3),
        Action(type="type", text="hello world\nline two"),
        Action(type="key", keys="ctrl+shift+s"),
        Action(type="wait", duration_ms=750),
        Action(type="annotate", shape="circle", x=790, y=320, to_x=860, to_y=320, text="The sun"),
        Action(type="annotate", shape="arrow", x=10, y=10, to_x=90, to_y=90, text=None),
        Action(type="ask", text="Which file?"),
        Action(type="done", text="All set."),
        Action(type="noop", text="nothing"),
    ],
)
def test_every_action_roundtrips(action):
    tokens = encode_action_v2(action, 1280, 800)
    assert tokens[0] == ACTION_TOKENS_V2[action.type]
    decoded = decode_action_v2(tokens, 1280, 800)
    assert decoded.type == action.type
    if action.type in {"click", "double_click", "right_click"}:
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1
        assert decoded.label == action.label
    elif action.type == "drag":
        for a, b in [(decoded.x, action.x), (decoded.y, action.y), (decoded.to_x, action.to_x), (decoded.to_y, action.to_y)]:
            assert abs(a - b) <= 1
    elif action.type == "annotate":
        assert decoded.shape == action.shape and decoded.text == action.text
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1
        if action.to_x is not None:
            assert abs(decoded.to_x - action.to_x) <= 1 and abs(decoded.to_y - action.to_y) <= 1
    elif action.type in {"open_app", "type", "key", "ask", "done", "noop"}:
        assert decoded.text == action.text if action.type != "key" else decoded.keys == action.keys
    elif action.type == "scroll":
        assert decoded.amount == action.amount
        assert (decoded.axis or "vertical") == (action.axis or "vertical")
        assert (decoded.fingers or 2) == (action.fingers or 2)
    elif action.type == "wait":
        assert decoded.duration_ms == action.duration_ms
    elif action.type == "move":
        assert abs(decoded.x - action.x) <= 1 and abs(decoded.y - action.y) <= 1


def test_chunk_roundtrip():
    actions = [Action(type="click", x=76, y=124, label="Notes"), Action(type="type", text="hi"), Action(type="done", text="ok")]
    tokens = encode_chunk_v2(actions, 1280, 800)
    assert tokens[0] == "<|chunk_bos|>" and tokens[-1] == "<|chunk_eos|>"
    decoded = decode_chunk_v2(tokens, 1280, 800)
    assert [a.type for a in decoded] == ["click", "type", "done"]
    assert decoded[1].text == "hi"


def test_codec_validation_errors():
    with pytest.raises(ActionError):
        encode_action_v2(Action(type="teleport"), 1280, 800)
    with pytest.raises(ActionError):
        decode_action_v2([])
    with pytest.raises(ActionError):
        decode_action_v2(["<|act_click|>", "<|x_001|>"], 1280, 800)
    with pytest.raises(ActionError):
        decode_action_v2(["<|act_click|>", "bad", "<|y_001|>", "x"], 1280, 800)
    with pytest.raises(ActionError):
        decode_chunk_v2(["<|act_done|>", "x"], 1280, 800)
    assert decode_chunk_v2(["<|chunk_bos|>", "<|chunk_eos|>"], 1280, 800) == []


def test_special_token_vocab_unique():
    toks = special_tokens_v2()
    assert len(toks) == len(set(toks))
    assert sum(parse_coord_token(token) is not None for token in toks) == 2002
    assert len(toks) == 2052  # 2,002 coordinate + 40 action + 10 structural tokens
    assert "<|act_click|>" in toks and "<|act_open_app|>" in toks
    assert "<|chunk_bos|>" in toks and "<|conf|>" in toks
    assert "<|x_1000|>" in toks and "<|y_1000|>" in toks and "<|x_1001|>" not in toks


def test_confidence_tokens_roundtrip_and_validation():
    assert confidence_tokens(87.25) == ["<|conf|>", "87.2"]
    assert confidence_tokens(100) == ["<|conf|>", "100"]
    assert parse_confidence_tokens(["<|conf|>", "87.2"]) == 87.2
    assert parse_confidence_tokens(["<|conf|>", "87.2", "<|text_end|>"]) == 87.2
    assert parse_confidence_tokens(["<|act_click|>"]) is None
    for bad in (-1, 101, float("nan"), True):
        with pytest.raises(ActionError):
            confidence_tokens(bad)
    with pytest.raises(ActionError):
        parse_confidence_tokens(["<|conf|>", "101"])
