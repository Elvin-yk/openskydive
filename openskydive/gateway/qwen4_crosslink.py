"""Local CrossLink audio sidecar for the Qwen4 gateway adapter.

This module is optional: the standard Qwen4 adapter never imports it unless
``OPENSKYDIVE_QWEN4_CROSSLINK=1``.  It runs the frozen TLive AuT audio tower on
the local CPU, computes the S CrossLink audio slots for a recorded PCM16 clip,
and writes the adapter-side tensors that the patched local llama.cpp Qwen4
graph reads from ``LLAMA_CROSSLINK_FILE``.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import struct
import threading
from pathlib import Path

import numpy as np

AUDIO_DIM = 4096
HC_DIM = 8192
SLOT_SAMPLES = 3840  # 240 ms at 16 kHz
DEFAULT_ADAPTER = ""
DEFAULT_AUT_DIR = ""
DEFAULT_OUTPUT = "crosslink_input.bin"


def _aut_output_lengths(feature_lens: np.ndarray | list[int], n_window: int = 50) -> np.ndarray:
    lengths = np.asarray(feature_lens, dtype=np.int64)
    leave = lengths % (n_window * 2)
    feat = np.where(leave > 0, (leave - 1) // 2 + 1, 0)
    out = np.where(feat > 0, ((feat - 1) // 2 + 1 - 1) // 2 + 1, 0)
    out = out + (lengths // (n_window * 2)) * 13
    return out.astype(np.int64)


def _pool_tokens_to_slots(tokens, num_slots: int, total_frames: float):
    import torch

    n_tok, dim = int(tokens.shape[0]), int(tokens.shape[1])
    if n_tok <= 0:
        raise ValueError("AuT returned zero tokens")
    tok_edges = np.linspace(0.0, float(total_frames), n_tok + 1, dtype=np.float64)
    slot_edges = np.arange(num_slots + 1, dtype=np.float64) * 24.0
    lo = np.maximum(slot_edges[:-1, None], tok_edges[None, :-1])
    hi = np.minimum(slot_edges[1:, None], tok_edges[None, 1:])
    w = np.maximum(hi - lo, 0.0)
    w_sum = w.sum(axis=1, keepdims=True)
    valid = w_sum[:, 0] > 1e-9
    w = np.divide(w, np.where(w_sum > 1e-9, w_sum, 1.0))
    weights = torch.from_numpy(w.astype(np.float32)).to(device=tokens.device, dtype=torch.float32)
    pooled = weights @ tokens.float()
    if not bool(valid.all()):
        pooled[~torch.from_numpy(valid).to(pooled.device)] = 0
    return pooled.to(dtype=torch.float16)


class LocalCrosslink:
    """Thread-safe lazy AuT + CrossLink adapter bridge for one llama-server."""

    def __init__(self, adapter_path: str | None = None, aut_dir: str | None = None, output_path: str | None = None) -> None:
        adapter = adapter_path or os.environ.get("OPENSKYDIVE_QWEN4_CROSSLINK_ADAPTER") or DEFAULT_ADAPTER
        aut_dir_value = aut_dir or os.environ.get("OPENSKYDIVE_QWEN4_CROSSLINK_AUT_DIR") or DEFAULT_AUT_DIR
        if not adapter:
            raise RuntimeError("CrossLink audio requires OPENSKYDIVE_QWEN4_CROSSLINK_ADAPTER (crosslink_adapter.pt)")
        if not aut_dir_value:
            raise RuntimeError("CrossLink audio requires OPENSKYDIVE_QWEN4_CROSSLINK_AUT_DIR (audio_tower.safetensors + audio_config.json)")
        self.adapter_path = Path(adapter)
        self.aut_dir = Path(aut_dir_value)
        self.output_path = Path(output_path or os.environ.get("OPENSKYDIVE_QWEN4_CROSSLINK_FILE") or DEFAULT_OUTPUT)
        self._lock = threading.Lock()
        self._torch = None
        self._tower = None
        self._cfg = None
        self._fe = None
        self._adapter = None
        self._last_hash: str | None = None
        self._last_slots = 0

    def _ensure(self) -> None:
        if self._tower is not None:
            return
        import torch
        from transformers import WhisperFeatureExtractor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoderConfig,
        )
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
        )
        from safetensors.torch import load_file

        cfg_dict = json.loads((self.aut_dir / "audio_config.json").read_text(encoding="utf-8"))
        cfg_dict.pop("model_type", None)
        cfg = Qwen3OmniMoeAudioEncoderConfig(**cfg_dict)
        tower = Qwen3OmniMoeAudioEncoder(cfg)
        state = load_file(str(self.aut_dir / "audio_tower.safetensors"), device="cpu")
        missing, unexpected = tower.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"AuT load mismatch missing={missing[:4]} unexpected={unexpected[:4]}")
        tower = tower.to(device="cpu", dtype=torch.float32).eval()
        for p in tower.parameters():
            p.requires_grad_(False)

        ck = torch.load(str(self.adapter_path), map_location="cpu", weights_only=False)
        if ck.get("kind") != "qwen4_crosslink_audio_adapter":
            raise ValueError(f"not a CrossLink adapter checkpoint: {self.adapter_path}")
        sd = {k: (v.float().contiguous() if v.dtype.is_floating_point else v) for k, v in ck["state_dict"].items()}
        qsa = list(ck["qsa_indices"])
        norm = [sd[f"site_norms.{i}.weight"] for i in range(len(qsa))]
        down = [sd[f"site_down.{i}.weight"] for i in range(len(qsa))]
        gates = sd["site_gates"]
        up = [(sd[f"site_up.{i}.weight"] * torch.sigmoid(gates[i])).contiguous() for i in range(len(qsa))]
        fe = WhisperFeatureExtractor(
            feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=300,
            n_fft=400, padding_value=0.0, dither=0.0,
        )
        self._torch = torch
        self._cfg = cfg
        self._tower = tower
        self._fe = fe
        self._adapter = {
            "audio_projector": sd["audio_projector.weight"],
            "layer0_proj": sd["layer0_proj.weight"],
            "audio_ctx_projector": sd["audio_ctx_projector.weight"],
            "audio_ctx_out": sd["audio_ctx_out.weight"],
            "qsa": qsa,
            "norm": norm,
            "down": down,
            "up": up,
        }

    def _slots_from_pcm(self, pcm16: bytes):
        torch = self._torch
        audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size == 0:
            raise ValueError("empty audio")
        f = self._fe(audio, sampling_rate=16000, return_tensors="np", padding=False)["input_features"]
        if f.ndim == 3:
            f = f[0]
        f = f.astype(np.float32)
        length = int(f.shape[-1])
        input_features = torch.from_numpy(f).to(device="cpu", dtype=torch.float32)
        feature_lens = torch.tensor([length], dtype=torch.long, device="cpu")
        with torch.no_grad():
            out = self._tower(input_features=input_features, feature_lens=feature_lens)
            tokens = out.last_hidden_state
        out_lens = _aut_output_lengths([length], n_window=int(self._cfg.n_window))
        if int(out_lens.sum()) != int(tokens.shape[0]):
            raise RuntimeError(f"AuT token count mismatch formula={int(out_lens.sum())} actual={int(tokens.shape[0])}")
        n_slots = max(1, int(math.ceil(audio.size / float(SLOT_SAMPLES))))
        return _pool_tokens_to_slots(tokens[: int(out_lens[0])], n_slots, float(length)).float(), n_slots

    def _write_input(self, slots, n_slots: int) -> None:
        torch = self._torch
        import torch.nn.functional as F

        a = self._adapter
        with torch.no_grad():
            emb = slots @ a["audio_projector"].T
            layer0 = emb @ a["layer0_proj"].T
            pooled = emb.mean(dim=0)
            ctx = F.silu(pooled @ a["audio_ctx_projector"].T) @ a["audio_ctx_out"].T
        qsa = a["qsa"]
        out = self.output_path
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(b"CLNK")
            f.write(struct.pack("<iiii", 1, int(n_slots), 0, len(qsa)))
            f.write(struct.pack("<i", HC_DIM))
            f.write(struct.pack(f"<{len(qsa)}i", *qsa))
            f.write(layer0.numpy().astype("<f4").tobytes())
            f.write(ctx.numpy().astype("<f4").tobytes())
            for i in range(len(qsa)):
                f.write(a["norm"][i].numpy().astype("<f4").tobytes())
                f.write(a["down"][i].numpy().astype("<f4").tobytes())
                f.write(a["up"][i].numpy().astype("<f4").tobytes())
        os.replace(tmp, out)

    def prepare(self, pcm16: bytes) -> int:
        """Compute slots for a PCM16 16 kHz mono clip and write the llama.cpp input file."""
        if not pcm16:
            raise ValueError("empty audio")
        digest = hashlib.sha256(pcm16).hexdigest()
        with self._lock:
            if self._last_hash == digest and self.output_path.is_file():
                return self._last_slots
            self._ensure()
            slots, n_slots = self._slots_from_pcm(pcm16)
            self._write_input(slots, n_slots)
            self._last_hash = digest
            self._last_slots = int(n_slots)
            # Keep RAM headroom for the local 35B server: unload the CPU AuT
            # tower after each new clip; the same clip is served from cache.
            self._tower = None
            self._cfg = None
            self._fe = None
            self._adapter = None
            self._torch = None
            gc.collect()
            return int(n_slots)

    @staticmethod
    def marker_tokens(n_slots: int) -> str:
        return "<|audio_pad|>" * max(0, int(n_slots))
