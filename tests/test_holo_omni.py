"""Lightweight tests for the optional Holo Omni audio-adapter helpers."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from training.holo_omni_common import (
    AudioProjector,
    decoder_ids_for,
    normalize_transcript,
    resample_features,
    response_text,
)


def test_audio_projector_shape_and_grad():
    proj = AudioProjector(768, 1024)
    x = torch.randn(5, 768)
    y = proj(x)
    assert y.shape == (5, 1024)
    y.sum().backward()
    assert proj.net[1].weight.grad is not None


def test_response_text_uses_normalized_center():
    rec = {"bbox": [100, 50, 300, 150], "screen_size": [1000, 500]}
    assert json.loads(response_text(rec)) == {"x": 200, "y": 200}
    edge = {"bbox": [0, 0, 2000, 1000], "screen_size": [1000, 500]}
    assert json.loads(response_text(edge)) == {"x": 999, "y": 999}


def test_transcript_normalization():
    assert normalize_transcript("Click the button labeled \"Save\".") == "the button labeled save"
    assert normalize_transcript("  The tab labeled \"Files\". ") == "the tab labeled files"


def test_resample_features_fixed_and_variable():
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    assert resample_features(x, 0).shape == (4, 3)
    assert resample_features(x, 4).shape == (4, 3)
    y = resample_features(x, 8)
    assert y.shape == (8, 3)
    assert torch.isfinite(y).all()
    one = torch.ones(1, 3)
    assert resample_features(one, 8).shape == (8, 3)


def test_decoder_ids_for_limits():
    class Tok:
        def __init__(self):
            self.vocab = {
                "<|startoftranscript|>": 1, "<|en|>": 2,
                "<|transcribe|>": 3, "<|notimestamps|>": 4, "<|endoftext|>": 5,
            }

        def __call__(self, text, add_special_tokens=False):
            n = len(text.split())
            class Out:
                input_ids = [10 + i for i in range(n)]
            return Out()

        def convert_tokens_to_ids(self, tokens):
            if isinstance(tokens, list):
                return [self.vocab[t] for t in tokens]
            return self.vocab[tokens]

    tok = Tok()
    encoded = decoder_ids_for(tok, "the save button")
    assert encoded is not None
    ids, n_text = encoded
    assert n_text == 3 and ids[0] == 1 and ids[-1] == 5 and len(ids) == 8
    assert decoder_ids_for(tok, "") is None
    assert decoder_ids_for(tok, " ".join(["word"] * 200)) is None
