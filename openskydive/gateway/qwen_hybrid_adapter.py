"""OpenSkydive Gateway Adapter for White-Box Qwen3.5 Cross-Frame HybridCache & Activation Gating.

Serves ``openskydive gateway --provider qwen-hybrid --model /data/models/Qwen3.5-4B`` over
``openskydive.gateway.v1`` WebSocket so any remote Linux/macOS/Windows client (including
``openskydive serve --browser ... --vision-only --realtime``) drives a live cross-frame
Append-Only HybridCache (DeltaNet O(1) + Full-Attention KV) with white-box activation telemetry.
"""

from __future__ import annotations

import asyncio
import logging
import re
from threading import Lock
import time
from typing import Any, AsyncIterator

import torch
import torch.nn.functional as F

from ..protocol import MODEL_UNAVAILABLE, FramePacket, ProtocolError, validate_norm1000_action
from .adapters import AdapterCapabilities, AdapterEvent, AdapterSession, InferenceAdapter, SessionConfig, TurnRequest
from .qwen_hybrid_kv import HybridKVSession, QwenHybridKVEngine

logger = logging.getLogger("openskydive.gateway.qwen_hybrid")

_KEY_MAP = {
    "Left": "left",
    "Right": "right",
    "Up": "up",
    "Down": "down",
    "Enter": "enter",
    "Tab": "tab",
    "Escape": "esc",
    "Space": "space",
}


def _extract_quoted_literal(text: str) -> str | None:
    matches = re.findall(r'"([^"\r\n]+)"|“([^”\r\n]+)”|‘([^’\r\n]+)’', text)
    if len(matches) != 1:
        return None
    val = "".join(matches[0])
    return val if 0 < len(val) <= 512 and val.isprintable() else None


class QwenHybridKVAdapter(InferenceAdapter):
    """First-class openskydive.gateway.v1 adapter backed by QwenHybridKVEngine."""

    route = "qwen-hybrid"
    profiles = ("auto", "realtime", "local-realtime", "low-latency", "balanced")
    priority = 10

    def __init__(
        self,
        model_dir: str,
        *,
        cruise_pixels: int = 262144,
        inspect_pixels: int = 1048576,
        max_kv_tokens: int = 16384,
        enable_activation_gate: bool = True,
        enable_dynamic_inspect: bool = True,
    ) -> None:
        self.model_dir = model_dir
        self.cruise_pixels = int(cruise_pixels)
        self.inspect_pixels = int(inspect_pixels)
        self.max_kv_tokens = int(max_kv_tokens)
        self.enable_activation_gate = bool(enable_activation_gate)
        self.enable_dynamic_inspect = bool(enable_dynamic_inspect)
        self._engine: QwenHybridKVEngine | None = None
        self._device_lock = Lock()
        self._queue_lock = asyncio.Lock()

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(modes=("step", "realtime"), audio=False, temporal_frames=1, max_fps=16)

    def _ensure_engine(self) -> QwenHybridKVEngine:
        if self._engine is None:
            self._engine = QwenHybridKVEngine(
                self.model_dir,
                cruise_pixels=self.cruise_pixels,
                inspect_pixels=self.inspect_pixels,
                dtype=torch.bfloat16,
                use_vision_graph=True,
            )
        return self._engine

    def preload(self) -> None:
        with self._device_lock:
            self._ensure_engine()

    async def run_gpu(self, fn: Any, *args: Any) -> Any:
        def _locked() -> Any:
            with self._device_lock:
                engine = self._ensure_engine()
                return fn(engine, *args)

        async with self._queue_lock:
            return await asyncio.to_thread(_locked)

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _QwenHybridSession(self, cfg)


class _QwenHybridSession(AdapterSession):
    def __init__(self, owner: QwenHybridKVAdapter, cfg: SessionConfig) -> None:
        self.owner = owner
        self.cfg = cfg
        self._kv_session: HybridKVSession | None = None
        self._latest_frame: FramePacket | None = None
        self._active_turn: str | None = None
        self._closed = False
        self._corrections: list[str] = []
        self._interrupted_count: int = 0
        self._pending_bargein_note: bool = False
        self._voice_browser_mode: bool = (cfg.task or "").lstrip().startswith("[VOICE_BROWSER]")

    async def push_frame(self, frame: FramePacket) -> None:
        if not self._closed:
            self._latest_frame = frame

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    def _step_voice_browser_sync(self, engine: QwenHybridKVEngine, req: TurnRequest) -> dict[str, Any]:
        """Full-duplex voice-commanded Linux browser lifecycle + open-domain URL reasoning via live HybridCache.

        Zero hardcoded site regexes: Qwen3.5 itself sees the current browser screenshot pixels + live
        voice transcript (including single-breath self-corrections like '打开哔哩哔哩，哦不对，打开小红书')
        inside the Append-Only HybridCache and emits a general browser control command.
        """
        raw_msgs = list(req.user_messages or [])
        client_barge_notes = [m for m in raw_msgs if m.startswith("[BARGE-IN")]
        utt_msgs = [m for m in raw_msgs if not m.startswith("[BARGE-IN")]
        if utt_msgs:
            voice_utt = utt_msgs[-1]
        elif self._corrections:
            non_sys = [m for m in self._corrections if not m.startswith("[BARGE-IN")]
            voice_utt = non_sys[-1] if non_sys else self._corrections[-1]
        else:
            voice_utt = self.cfg.task.replace("[VOICE_BROWSER]", "").strip()

        if self._kv_session is None or self._kv_session.seq_len >= self.owner.max_kv_tokens:
            sys_prompt = (
                "You are a full-duplex voice-driven Linux browser control agent watching live screenshots.\n"
                "For each new user voice utterance and screenshot, reply with EXACTLY ONE command line:\n"
                "- OPEN_BROWSER              (launch/open the browser)\n"
                "- OPEN_URL <https://...>    (navigate to the website requested by the user)\n"
                "- CLOSE_TABS                (close all open browser tabs)\n"
                "- CLOSE_BROWSER             (close/quit the browser completely)\n"
                "- WAIT                      (user said '哦不对'/'不对'/'停'/'等等' to interrupt, or incomplete phrase)\n"
                "- DONE                      (only when the exact requested website is ALREADY open on the current screenshot)\n"
                "CRITICAL RULES:\n"
                "1. If a single utterance contains a self-correction (e.g. '打开A，哦不对，打开B'), "
                "IGNORE the retracted first part (A) and execute ONLY the corrected final intent (B).\n"
                "2. Judge browser state ONLY from the CURRENT screenshot: NEVER output DONE if the user asks to "
                "open a site that is NOT visibly displayed on the current screenshot (even if an earlier turn attempted "
                "to open it and was cancelled by barge-in or closed).\n"
                "3. Output ONLY the single command line with no extra commentary."
            )
            self._kv_session = engine.init_session(voice_utt or "Linux browser voice control", system_prompt=sys_prompt)

        s = self._kv_session
        img = req.frame.to_pil()
        barge_parts: list[str] = []
        if self._pending_bargein_note:
            barge_parts.append("[BARGE-IN CANCELLED: Previous in-flight GPU turn was aborted by user voice interrupt.]")
            self._pending_bargein_note = False
        barge_parts.extend(client_barge_notes)
        barge_note = (" " + " ".join(barge_parts)) if barge_parts else ""

        step_prompt = (
            f"Frame {s.frame_count + 1}.{barge_note} "
            f"Last action: {s.last_action_str}. "
            f"Latest user voice transcript: \"{voice_utt}\"\n"
            "Inspect the screenshot + transcript and output ONE command line."
        )
        last_hidden, _, tel, _, _ = engine.append_frame_step(
            s, img, step_prompt, pixel_budget=engine.cruise_pixels
        )

        stop_ids = {engine._tok_im_end}
        if isinstance(engine.tokenizer.eos_token_id, int):
            stop_ids.add(engine.tokenizer.eos_token_id)

        gen_ids: list[int] = []
        t_dec0 = time.perf_counter()
        with torch.inference_mode():
            nxt = int(engine.lm_head(last_hidden)[0].argmax(dim=-1).item())
            for _ in range(18):
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                h_step, s.cache, s.seq_len, s.pos_cursor = engine._forward_chunk(
                    torch.tensor([[nxt]], dtype=torch.long),
                    vis_features=None,
                    grid=None,
                    cache=s.cache,
                    seq_offset=s.seq_len,
                    pos_cursor=s.pos_cursor,
                )
                so_far = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if "\n" in so_far:
                    break
                nxt = int(engine.lm_head(h_step[:, -1, :])[0].argmax(dim=-1).item())
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        raw_cmd = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip()
        commit_ms = engine.queue_action_commit(s, "", last_action_label=raw_cmd or "WAIT")

        upper = raw_cmd.upper()
        if upper.startswith("OPEN_URL"):
            url = raw_cmd[len("OPEN_URL") :].strip().strip("<>\"' ")
            if url and not url.startswith(("http://", "https://")):
                url = "https://" + url
            action: dict[str, Any] = {"type": "open_app", "text": f"url:{url}"}
            detail_tag = f"OPEN_URL {url}"
        elif upper.startswith("OPEN_BROWSER"):
            action = {"type": "open_app", "text": "browser"}
            detail_tag = "OPEN_BROWSER"
        elif upper.startswith("CLOSE_TABS") or upper.startswith("CLOSE_ALL_TABS"):
            action = {"type": "key", "keys": "ctrl+shift+w"}
            detail_tag = "CLOSE_TABS"
        elif upper.startswith("CLOSE_BROWSER"):
            action = {"type": "key", "keys": "alt+f4"}
            detail_tag = "CLOSE_BROWSER"
        elif upper.startswith("DONE"):
            action = {"type": "done"}
            detail_tag = "DONE"
        else:
            tel.early_exit_silent = True
            action = {"type": "wait", "duration_ms": 200}
            detail_tag = f"WAIT ({raw_cmd or 'silent'})"

        tel.decode_ms = round(decode_ms, 2)
        tel.commit_ms = round(commit_ms, 2)
        tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.decode_ms + tel.commit_ms, 2)
        thought = (
            f"[HybridKV-Voice F{tel.frame_idx} | seq={tel.seq_len} tok | DeltaNet={tel.deltanet_mem_mb:.1f}MB "
            f"FullKV={tel.full_attn_kv_mb:.1f}MB | ViT_cos={tel.vis_cos_sim} | {tel.total_ms:.0f}ms] "
            f"utt='{voice_utt}' -> {detail_tag}"
        )
        return {
            "action": validate_norm1000_action(action),
            "thought": thought,
            "input_tokens": tel.visual_tokens + 32,
            "output_tokens": max(1, len(gen_ids)),
        }

    def _step_sync(self, engine: QwenHybridKVEngine, req: TurnRequest) -> dict[str, Any]:
        if self._voice_browser_mode:
            return self._step_voice_browser_sync(engine, req)
        task = self._corrections[-1] if self._corrections else self.cfg.task
        if self._kv_session is None or self._kv_session.seq_len >= self.owner.max_kv_tokens:
            self._kv_session = engine.init_session(task)

        s = self._kv_session
        img = req.frame.to_pil()
        extra_note = f" Latest user note: {self._corrections[-1]}." if self._corrections else ""
        step_prompt = (
            f"Frame {s.frame_count + 1}. Last action: {s.last_action_str}.{extra_note} "
            "Observe the screenshot and choose ONE action word."
        )
        _, scores, tel, grid, vis_feat = engine.append_frame_step(
            s, img, step_prompt, pixel_budget=engine.cruise_pixels
        )

        # Evaluate top action + Wait probability from white-box logits
        top_word = tel.top_action
        probs = F.softmax(torch.tensor([scores[w] for w in engine.action_words]), dim=-1)
        wait_prob = float(probs[engine.action_words.index("Wait")].item())
        done_prob = float(probs[engine.action_words.index("Done")].item())

        action: dict[str, Any]
        detail_tag = top_word
        out_tokens = 1

        if top_word == "Done" or done_prob >= 0.55:
            commit_ms = engine.queue_action_commit(s, "Done", last_action_label="Done")
            tel.commit_ms = round(commit_ms, 2)
            action = {"type": "done"}
            detail_tag = f"Done (p={done_prob:.2f})"
        elif self.owner.enable_activation_gate and (top_word == "Wait" or wait_prob >= 0.42):
            tel.early_exit_silent = True
            commit_ms = engine.queue_action_commit(s, "Wait", last_action_label="Wait")
            tel.commit_ms = round(commit_ms, 2)
            action = {"type": "wait", "duration_ms": 180}
            detail_tag = f"Wait/<SILENT> early-exit (p_wait={wait_prob:.2f})"
        elif top_word in _KEY_MAP:
            commit_ms = engine.queue_action_commit(s, top_word, last_action_label=top_word)
            tel.commit_ms = round(commit_ms, 2)
            action = {"type": "key", "keys": _KEY_MAP[top_word]}
        elif top_word == "Scroll":
            direction = -4 if scores.get("Up", -99.0) > scores.get("Down", -99.0) else 4
            commit_ms = engine.queue_action_commit(s, f"Scroll {direction}", last_action_label=f"Scroll {direction}")
            tel.commit_ms = round(commit_ms, 2)
            action = {"type": "scroll", "amount": direction}
        elif top_word == "Type":
            literal = _extract_quoted_literal(task)
            if literal:
                commit_ms = engine.queue_action_commit(s, f'Type "{literal}"', last_action_label=f'Type "{literal}"')
                tel.commit_ms = round(commit_ms, 2)
                action = {"type": "type", "text": literal}
            else:
                commit_ms = engine.queue_action_commit(s, "Wait", last_action_label="Wait")
                tel.commit_ms = round(commit_ms, 2)
                action = {"type": "ask", "text": "Please quote the exact text to type."}
        else:
            # Click: resolve clean visual UI element description from LIVE cross-frame HybridCache,
            # NEVER appending raw coordinates into the assistant turn (eliminates multi-turn exposure bias).
            sub_ids = engine.tokenizer.encode("Click: ", add_special_tokens=False)
            gen_ids: list[int] = []
            stop_ids = {engine._tok_im_end}
            if isinstance(engine.tokenizer.eos_token_id, int):
                stop_ids.add(engine.tokenizer.eos_token_id)

            t_dec0 = time.perf_counter()
            with torch.inference_mode():
                h_sub, s.cache, s.seq_len, s.pos_cursor = engine._forward_chunk(
                    torch.tensor([sub_ids], dtype=torch.long),
                    vis_features=None,
                    grid=None,
                    cache=s.cache,
                    seq_offset=s.seq_len,
                    pos_cursor=s.pos_cursor,
                )
                nxt = int(engine.lm_head(h_sub[:, -1, :])[0].argmax(dim=-1).item())
                for _ in range(8):
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    h_step, s.cache, s.seq_len, s.pos_cursor = engine._forward_chunk(
                        torch.tensor([[nxt]], dtype=torch.long),
                        vis_features=None,
                        grid=None,
                        cache=s.cache,
                        seq_offset=s.seq_len,
                        pos_cursor=s.pos_cursor,
                    )
                    so_far = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if "\n" in so_far or "(" in so_far or "." in so_far:
                        break
                    nxt = int(engine.lm_head(h_step[:, -1, :])[0].argmax(dim=-1).item())
            raw_phrase = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
            target_phrase = raw_phrase.split("\n", 1)[0].split("(", 1)[0].strip().strip(".\"' ") or task

            point, unc, loc_ms = engine.localize_with_uncertainty(
                img, target_phrase, pixel_budget=engine.cruise_pixels, vis_features_and_grid=(grid, vis_feat)
            )
            tel.coord_entropy_x = unc["coord_entropy_x"]
            tel.coord_entropy_y = unc["coord_entropy_y"]
            tel.coord_min_prob = unc["coord_min_prob"]

            no_effect = (
                s.frame_count > 1
                and tel.vis_cos_sim is not None
                and tel.vis_cos_sim > 0.995
                and s.last_action_str.startswith("Click")
            )
            high_unc = unc["coord_entropy_x"] > 0.32 or unc["coord_entropy_y"] > 0.32 or unc["coord_min_prob"] < 0.45
            if self.owner.enable_dynamic_inspect and (no_effect or high_unc or point is None):
                tel.triggered_inspect = True
                tel.inspect_reason = "no_visual_effect" if no_effect else "high_coord_entropy"
                p_hi, unc_hi, loc_hi_ms = engine.localize_with_uncertainty(
                    img, target_phrase, pixel_budget=engine.inspect_pixels, vis_features_and_grid=None
                )
                loc_ms += loc_hi_ms
                if p_hi is not None:
                    point = p_hi
                    tel.coord_entropy_x = unc_hi["coord_entropy_x"]
                    tel.coord_entropy_y = unc_hi["coord_entropy_y"]
                    tel.coord_min_prob = unc_hi["coord_min_prob"]

            if point is not None:
                commit_ms = engine.queue_action_commit(s, "", last_action_label=f'Click "{target_phrase}"')
                action = {"type": "click", "x": int(point[0]), "y": int(point[1])}
                detail_tag = f"Click '{target_phrase}' -> ({point[0]}, {point[1]})"
            else:
                commit_ms = engine.queue_action_commit(s, "", last_action_label="Wait")
                action = {"type": "wait", "duration_ms": 180}
                detail_tag = f"Click fallback Wait ('{target_phrase}')"
            tel.decode_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
            tel.commit_ms = round(commit_ms, 2)
            out_tokens = max(1, len(gen_ids) + 4)

        tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.decode_ms + tel.commit_ms, 2)
        thought = (
            f"[HybridKV F{tel.frame_idx} | seq={tel.seq_len} tok | DeltaNet={tel.deltanet_mem_mb:.1f}MB "
            f"FullKV={tel.full_attn_kv_mb:.1f}MB | ViT_cos={tel.vis_cos_sim} | "
            f"inspect={tel.triggered_inspect} | {tel.total_ms:.0f}ms] {detail_tag}"
        )
        return {
            "action": validate_norm1000_action(action),
            "thought": thought,
            "input_tokens": tel.visual_tokens + 24,
            "output_tokens": out_tokens,
        }

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._active_turn is not None:
            raise RuntimeError("HybridKV session is closed or already inferring")
        self._active_turn = req.turn_id
        if req.user_messages:
            self._corrections.extend(req.user_messages)
            self._corrections = self._corrections[-4:]
        try:
            res = await self.owner.run_gpu(self._step_sync, req)
            if self._active_turn != req.turn_id or self._closed:
                return
            yield AdapterEvent("thought", {"text": res["thought"]})
            yield AdapterEvent("action", {"action": res["action"], "thought": res["thought"], "message": ""})
            yield AdapterEvent(
                "usage",
                {
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "total_tokens": res["input_tokens"] + res["output_tokens"],
                },
            )
            finish = res["action"]["type"] if res["action"]["type"] in {"done", "ask"} else "actions"
            yield AdapterEvent("turn_completed", {"finish_reason": finish, "action_count": 1})
        except Exception as exc:
            logger.exception("qwen-hybrid inference failed")
            err = ProtocolError(MODEL_UNAVAILABLE, f"qwen-hybrid failed: {exc}", retryable=False)
            yield AdapterEvent("error", err.to_error_dict())
        finally:
            if self._active_turn == req.turn_id:
                self._active_turn = None

    async def cancel(self, turn_id: str) -> None:
        self._interrupted_count += 1
        self._pending_bargein_note = True
        if self._active_turn == turn_id:
            self._active_turn = None

    async def close(self) -> None:
        self._closed = True
        self._active_turn = None
        self._kv_session = None
        self._latest_frame = None
