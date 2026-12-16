"""OpenSkydive Gateway Adapter for White-Box Qwen3.5 Cross-Frame HybridCache & Activation Gating.

Serves ``openskydive gateway --provider qwen-hybrid --model /data/models/Qwen3.5-4B`` over
``openskydive.gateway.v1`` WebSocket so any remote Linux/macOS/Windows client (including
``openskydive serve --browser ... --realtime``) drives a **single unified** live cross-frame
Append-Only HybridCache (DeltaNet O(1) + Full-Attention KV) covering BOTH:
  1. Full-duplex voice browser lifecycle & open-domain URL navigation
     (OPEN_BROWSER, OPEN_URL <url>, CLOSE_TABS, CLOSE_BROWSER, mid-flight barge-in sync), AND
  2. Pure-pixel in-page CUA actions
     (CLICK <visual target> with white-box uncertainty-triggered 262K -> 1M px dynamic inspect,
      TYPE <text>, SCROLL UP/DOWN, KEY <key>, <SILENT>/WAIT early-exit, DONE).
"""

from __future__ import annotations

import asyncio
import logging
import re
from threading import Lock
import time
from typing import Any, AsyncIterator

import torch

from ..protocol import MODEL_UNAVAILABLE, FramePacket, ProtocolError, validate_norm1000_action
from .adapters import AdapterCapabilities, AdapterEvent, AdapterSession, InferenceAdapter, SessionConfig, TurnRequest
from .qwen_hybrid_kv import HybridKVSession, QwenHybridKVEngine

logger = logging.getLogger("openskydive.gateway.qwen_hybrid")

_KEY_MAP = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "escape": "esc",
    "esc": "esc",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
}

_UNIFIED_SYSTEM_PROMPT = (
    "You are a full-duplex Linux browser & GUI control agent watching live screenshots.\n"
    "For each new screenshot and user instruction (typed or spoken), output EXACTLY ONE action line:\n"
    "- OPEN_BROWSER              (launch/open the browser when asked or when browser is closed)\n"
    "- OPEN_URL <https://...>    (navigate directly to ANY website requested by the user; NEVER use TYPE or KEY to open a website)\n"
    "- CLOSE_TABS                (close all open browser tabs)\n"
    "- CLOSE_BROWSER             (close/quit the browser completely)\n"
    "- CLICK <short UI target>   (click a specific visible button, link, input box, or icon on the CURRENT screenshot)\n"
    "- TYPE <text>               (ONLY when the user explicitly says '输入'/'type' to type literal text into a webpage input — NEVER for website names)\n"
    "- SCROLL UP                 (scroll the current page up)\n"
    "- SCROLL DOWN               (scroll the current page down)\n"
    "- KEY <Enter|Escape|Tab|Backspace|Up|Down|Left|Right|Space>\n"
    "- WAIT                      (user said '哦不对'/'不对'/'停'/'等等' to interrupt, incomplete phrase, or waiting for UI to appear)\n"
    "- DONE                      (ONLY when the requested goal/website/state is ALREADY visibly completed on the CURRENT screenshot)\n"
    "CRITICAL RULES:\n"
    "1. If a single utterance contains a self-correction (e.g. '打开A，哦不对，打开B'), "
    "IGNORE the retracted first part (A) and execute ONLY the corrected final intent (B).\n"
    "2. If the user's utterance is an incomplete prefix with NO target website yet (e.g. '给我用浏览器打开'), output WAIT.\n"
    "3. Judge state ONLY from the CURRENT screenshot: NEVER output DONE if the requested website or UI step "
    "is NOT visibly completed in the current screenshot (even if an earlier turn attempted it and was cancelled or closed).\n"
    "4. For CLICK, name ONLY the clean visible UI target text/description (never coordinates).\n"
    "5. Output ONLY the single action line with no extra commentary."
)


def _strip_matching_quotes(text: str) -> str:
    s = (text or "").strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'") or (s[0] == "“" and s[-1] == "”")):
        return s[1:-1]
    return s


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

    async def push_frame(self, frame: FramePacket) -> None:
        if not self._closed:
            self._latest_frame = frame

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    def _step_unified_sync(self, engine: QwenHybridKVEngine, req: TurnRequest) -> dict[str, Any]:
        """Single unified HybridCache step supporting BOTH voice browser lifecycle AND pixel CUA."""
        raw_msgs = list(req.user_messages or [])
        client_barge_notes = [m for m in raw_msgs if m.startswith("[BARGE-IN")]
        utt_msgs = [m for m in raw_msgs if not m.startswith("[BARGE-IN")]
        if utt_msgs:
            active_goal = utt_msgs[-1]
        else:
            non_sys = [m for m in self._corrections if not m.startswith("[BARGE-IN")]
            active_goal = non_sys[-1] if non_sys else self.cfg.task.replace("[VOICE_BROWSER]", "").strip()

        if self._kv_session is None or self._kv_session.seq_len >= self.owner.max_kv_tokens:
            self._kv_session = engine.init_session(
                active_goal or "Linux browser control",
                system_prompt=_UNIFIED_SYSTEM_PROMPT,
            )

        s = self._kv_session
        img = req.frame.to_pil()

        barge_parts: list[str] = []
        if self._pending_bargein_note:
            barge_parts.append("[BARGE-IN CANCELLED: Previous in-flight GPU turn was aborted by user interrupt.]")
            self._pending_bargein_note = False
        barge_parts.extend(client_barge_notes)
        barge_note = (" " + " ".join(barge_parts)) if barge_parts else ""

        if utt_msgs:
            instr_line = (
                f'NEW user command just spoken: "{active_goal}" — execute it NOW on the current screenshot '
                "(only output DONE if this exact requested site/state is ALREADY visibly shown right now)."
            )
        else:
            instr_line = (
                f'Continuing goal: "{active_goal}" — inspect the current screenshot and output the next action (or DONE if completed).'
            )

        step_prompt = (
            f"Frame {s.frame_count + 1}.{barge_note} "
            f"Last action: {s.last_action_str}. "
            f"{instr_line}\n"
            "Output ONLY ONE action line."
        )
        last_hidden, _, tel, grid, vis_feat = engine.append_frame_step(
            s, img, step_prompt, pixel_budget=engine.cruise_pixels
        )

        stop_ids = {engine._tok_im_end}
        if isinstance(engine.tokenizer.eos_token_id, int):
            stop_ids.add(engine.tokenizer.eos_token_id)

        gen_ids: list[int] = []
        t_dec0 = time.perf_counter()
        with torch.inference_mode():
            nxt = int(engine.lm_head(last_hidden)[0].argmax(dim=-1).item())
            for _ in range(20):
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
        raw_cmd = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else "WAIT"
        upper = raw_cmd.upper()

        action: dict[str, Any]
        detail_tag = raw_cmd
        out_tokens = max(1, len(gen_ids))

        if upper.startswith("OPEN_URL"):
            url = raw_cmd[len("OPEN_URL") :].strip().strip("<>\"' ")
            if url and not url.startswith(("http://", "https://")):
                url = "https://" + url
            commit_ms = engine.queue_action_commit(s, "", last_action_label=f"OPEN_URL {url}")
            action = {"type": "open_app", "text": f"url:{url}"}
            detail_tag = f"OPEN_URL {url}"
        elif upper.startswith("OPEN_BROWSER"):
            commit_ms = engine.queue_action_commit(s, "", last_action_label="OPEN_BROWSER")
            action = {"type": "open_app", "text": "browser"}
            detail_tag = "OPEN_BROWSER"
        elif upper.startswith("CLOSE_TABS") or upper.startswith("CLOSE_ALL_TABS"):
            commit_ms = engine.queue_action_commit(s, "", last_action_label="CLOSE_TABS")
            action = {"type": "key", "keys": "ctrl+shift+w"}
            detail_tag = "CLOSE_TABS"
        elif upper.startswith("CLOSE_BROWSER"):
            commit_ms = engine.queue_action_commit(s, "", last_action_label="CLOSE_BROWSER")
            action = {"type": "key", "keys": "alt+f4"}
            detail_tag = "CLOSE_BROWSER"
        elif upper.startswith("CLICK"):
            target_phrase = raw_cmd[len("CLICK") :].lstrip(": ").split("(", 1)[0].strip().strip(".\"' ") or active_goal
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
                and s.last_action_str.upper().startswith("CLICK")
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

            decode_ms += loc_ms
            if point is not None:
                commit_ms = engine.queue_action_commit(s, "", last_action_label=f"CLICK {target_phrase}")
                action = {"type": "click", "x": int(point[0]), "y": int(point[1])}
                detail_tag = f"CLICK '{target_phrase}' -> ({point[0]}, {point[1]})"
            else:
                commit_ms = engine.queue_action_commit(s, "", last_action_label="WAIT")
                action = {"type": "wait", "duration_ms": 180}
                detail_tag = f"CLICK fallback WAIT ('{target_phrase}')"
            out_tokens += 4
        elif upper.startswith("TYPE"):
            literal = _strip_matching_quotes(raw_cmd[len("TYPE") :].lstrip(": ").strip())
            if literal.lower().startswith(("http://", "https://")):
                commit_ms = engine.queue_action_commit(s, "", last_action_label=f"OPEN_URL {literal}")
                action = {"type": "open_app", "text": f"url:{literal}"}
                detail_tag = f"OPEN_URL {literal}"
            elif literal:
                commit_ms = engine.queue_action_commit(s, "", last_action_label=f'TYPE "{literal}"')
                action = {"type": "type", "text": literal}
                detail_tag = f'TYPE "{literal}"'
            else:
                commit_ms = engine.queue_action_commit(s, "", last_action_label="WAIT")
                action = {"type": "wait", "duration_ms": 180}
                detail_tag = "TYPE empty -> WAIT"
        elif upper.startswith("SCROLL"):
            direction = -4 if "UP" in upper else 4
            label = "SCROLL UP" if direction < 0 else "SCROLL DOWN"
            commit_ms = engine.queue_action_commit(s, "", last_action_label=label)
            action = {"type": "scroll", "amount": direction}
            detail_tag = label
        elif upper.startswith("KEY"):
            raw_key = raw_cmd[len("KEY") :].lstrip(": ").strip().lower()
            mapped = _KEY_MAP.get(raw_key, raw_key or "enter")
            commit_ms = engine.queue_action_commit(s, "", last_action_label=f"KEY {mapped}")
            action = {"type": "key", "keys": mapped}
            detail_tag = f"KEY {mapped}"
        elif upper.startswith("DONE"):
            commit_ms = engine.queue_action_commit(s, "", last_action_label="DONE")
            action = {"type": "done"}
            detail_tag = "DONE"
        else:
            tel.early_exit_silent = True
            commit_ms = engine.queue_action_commit(s, "", last_action_label="WAIT")
            action = {"type": "wait", "duration_ms": 200}
            detail_tag = f"WAIT/<SILENT> ({raw_cmd or 'silent'})"

        tel.decode_ms = round(decode_ms, 2)
        tel.commit_ms = round(commit_ms, 2)
        tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.decode_ms + tel.commit_ms, 2)
        thought = (
            f"[HybridKV-Unified F{tel.frame_idx} | seq={tel.seq_len} tok | DeltaNet={tel.deltanet_mem_mb:.1f}MB "
            f"FullKV={tel.full_attn_kv_mb:.1f}MB | ViT_cos={tel.vis_cos_sim} | inspect={tel.triggered_inspect} | "
            f"{tel.total_ms:.0f}ms] goal='{active_goal}' -> {detail_tag}"
        )
        return {
            "action": validate_norm1000_action(action),
            "thought": thought,
            "input_tokens": tel.visual_tokens + 32,
            "output_tokens": out_tokens,
        }

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._active_turn is not None:
            raise RuntimeError("HybridKV session is closed or already inferring")
        self._active_turn = req.turn_id
        if req.user_messages:
            self._corrections.extend(req.user_messages)
            self._corrections = self._corrections[-6:]
        try:
            res = await self.owner.run_gpu(self._step_unified_sync, req)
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
