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
from collections import OrderedDict
import hashlib
import logging
import re
from threading import Event, Lock
import time
from typing import Any, AsyncIterator

import torch

from ..protocol import MODEL_UNAVAILABLE, FramePacket, ProtocolError, validate_norm1000_action
from .adapters import AdapterCapabilities, AdapterEvent, AdapterSession, InferenceAdapter, SessionConfig, TurnRequest
from .qwen_hybrid_kv import HybridKVSession, HybridKVSnapshot, QwenHybridKVEngine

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
        swa_full_kv_tokens: int = 3072,
        enable_patch_delta: bool = False,
        patch_delta_thresh: float = 0.04,
        enable_speculative_vit: bool = True,
        enable_triton_conv1d: bool = True,
        enable_activation_gate: bool = True,
        enable_dynamic_inspect: bool = True,
    ) -> None:
        self.model_dir = model_dir
        self.cruise_pixels = int(cruise_pixels)
        self.inspect_pixels = int(inspect_pixels)
        self.max_kv_tokens = int(max_kv_tokens)
        self.swa_full_kv_tokens = max(0, int(swa_full_kv_tokens))
        self.enable_patch_delta = bool(enable_patch_delta)
        self.patch_delta_thresh = float(patch_delta_thresh)
        self.enable_speculative_vit = bool(enable_speculative_vit)
        self.enable_triton_conv1d = bool(enable_triton_conv1d)
        self.enable_activation_gate = bool(enable_activation_gate)
        self.enable_dynamic_inspect = bool(enable_dynamic_inspect)
        self._engine: QwenHybridKVEngine | None = None
        self._device_lock = Lock()
        self._queue_lock = asyncio.Lock()

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(modes=("step", "realtime"), audio=False, temporal_frames=1, max_fps=30)

    def _ensure_engine(self) -> QwenHybridKVEngine:
        if self._engine is None:
            self._engine = QwenHybridKVEngine(
                self.model_dir,
                cruise_pixels=self.cruise_pixels,
                inspect_pixels=self.inspect_pixels,
                dtype=torch.bfloat16,
                use_vision_graph=True,
                swa_full_kv_tokens=self.swa_full_kv_tokens,
                enable_patch_delta=self.enable_patch_delta,
                patch_delta_thresh=self.patch_delta_thresh,
                enable_triton_conv1d=self.enable_triton_conv1d,
            )
            logger.info(
                "QwenHybridKVEngine ready (%s, type=%s): kernels=%s swa_tokens=%d patch_delta=%s speculative_vit=%s",
                self._engine.model_name,
                self._engine.model_type,
                self._engine.kernels_active,
                self.swa_full_kv_tokens,
                self.enable_patch_delta,
                self.enable_speculative_vit,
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


def _frame_digest(frame: FramePacket) -> bytes:
    return hashlib.blake2b(frame.data, digest_size=16).digest()


class _QwenHybridSession(AdapterSession):
    def __init__(self, owner: QwenHybridKVAdapter, cfg: SessionConfig) -> None:
        self.owner = owner
        self.cfg = cfg
        self._kv_session: HybridKVSession | None = None
        self._latest_frame: FramePacket | None = None
        self._active_turn: str | None = None
        self._active_cancel_event: Event | None = None
        self._last_completed_snapshot: HybridKVSnapshot | None = None
        self._closed = False
        self._corrections: list[str] = []
        self._interrupted_count: int = 0
        self._rollback_count: int = 0
        self._pending_bargein_note: bool = False
        # Speculative background ViT pre-encoding cache (LRU of max 2 frames, coalesces pending frames)
        self._vis_cache: OrderedDict[bytes, tuple[torch.Tensor, torch.Tensor, float]] = OrderedDict()
        self._pending_encode: tuple[bytes, FramePacket] | None = None
        self._encoding_key: bytes | None = None
        self._encode_task: asyncio.Task | None = None
        self.speculative_stats: dict[str, int] = {"encoded": 0, "hits": 0, "coalesced": 0}

    async def push_frame(self, frame: FramePacket) -> None:
        if self._closed:
            return
        self._latest_frame = frame
        if not self.owner.enable_speculative_vit:
            return
        key = _frame_digest(frame)
        if key in self._vis_cache or key == self._encoding_key:
            return
        if self._pending_encode is not None and self._pending_encode[0] != key:
            self.speculative_stats["coalesced"] += 1
        self._pending_encode = (key, frame)
        self._schedule_speculative_encode()

    def _schedule_speculative_encode(self) -> None:
        if self._closed or self._pending_encode is None or self._encode_task is not None or self._active_turn is not None:
            return
        self._encode_task = asyncio.create_task(self._run_speculative_encode(), name="qwen-hybrid-spec-vit")

    async def _run_speculative_encode(self) -> None:
        try:
            while not self._closed and self._pending_encode is not None and self._active_turn is None:
                key, frame = self._pending_encode
                self._pending_encode = None
                if key in self._vis_cache:
                    continue
                self._encoding_key = key
                try:
                    grid, feat, vit_ms = await self.owner.run_gpu(
                        lambda eng, f=frame: eng.encode_image(f.to_pil(), pixel_budget=eng.cruise_pixels)
                    )
                    if not self._closed:
                        self._vis_cache[key] = (grid, feat, vit_ms)
                        self._vis_cache.move_to_end(key)
                        while len(self._vis_cache) > 2:
                            self._vis_cache.popitem(last=False)
                        self.speculative_stats["encoded"] += 1
                except Exception:
                    logger.debug("Speculative ViT pre-encode skipped", exc_info=True)
                finally:
                    self._encoding_key = None
        finally:
            self._encode_task = None
            if not self._closed and self._pending_encode is not None and self._active_turn is None:
                self._schedule_speculative_encode()

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    def _step_unified_sync(
        self,
        engine: QwenHybridKVEngine,
        req: TurnRequest,
        cancel_event: Event,
    ) -> dict[str, Any]:
        """Single unified HybridCache step with SWA, Patch-Delta, speculative ViT hit, and atomic rollback."""
        raw_msgs = list(req.user_messages or [])
        client_barge_notes = [m for m in raw_msgs if m.startswith("[BARGE-IN")]
        utt_msgs = [m for m in raw_msgs if not m.startswith("[BARGE-IN")]
        if utt_msgs:
            active_goal = utt_msgs[-1]
        else:
            non_sys = [m for m in self._corrections if not m.startswith("[BARGE-IN")]
            active_goal = non_sys[-1] if non_sys else self.cfg.task.replace("[VOICE_BROWSER]", "").strip()

        if self._kv_session is None or (
            (engine.swa_full_kv_tokens <= 0 or getattr(engine, "has_indexed_attention", False))
            and self._kv_session.seq_len >= self.owner.max_kv_tokens
        ):
            self._kv_session = engine.init_session(
                active_goal or "Linux browser control",
                system_prompt=_UNIFIED_SYSTEM_PROMPT,
            )
            self._last_completed_snapshot = None

        s = self._kv_session
        rollback_ms: float | None = None
        # If the PREVIOUS completed turn was aborted mid-flight by voice barge-in (e.g. "哦不对"),
        # atomically roll back that aborted turn from DeltaNet + Full-Attn KV so zero stale action remains!
        if client_barge_notes and self._last_completed_snapshot is not None:
            rollback_ms = engine.rollback_session(s, self._last_completed_snapshot)
            self._last_completed_snapshot = None
            self._rollback_count += 1

        # Compact Full-Attn KV BEFORE taking pre-turn snapshot so rollback lengths are strictly monotonic
        if engine.swa_full_kv_tokens > 0:
            engine.compact_full_attn_kv(s, incoming_tokens=360)
        pre_turn_snap = engine.snapshot_session(s)

        img = req.frame.to_pil()
        frame_key = _frame_digest(req.frame)
        precomputed_vis: tuple[torch.Tensor, torch.Tensor, float] | None = None
        if frame_key in self._vis_cache:
            g_cached, f_cached, _ = self._vis_cache[frame_key]
            precomputed_vis = (g_cached, f_cached, 0.0)
            self.speculative_stats["hits"] += 1

        barge_parts: list[str] = []
        if self._pending_bargein_note:
            barge_parts.append("[BARGE-IN CANCELLED: Previous in-flight GPU turn was aborted and rolled back.]")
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
            s,
            img,
            step_prompt,
            pixel_budget=engine.cruise_pixels,
            precomputed_vis=precomputed_vis,
        )
        if cancel_event.is_set():
            engine.rollback_session(s, pre_turn_snap)
            self._rollback_count += 1
            return {"cancelled": True}

        stop_ids = {engine._tok_im_end}
        if isinstance(engine.tokenizer.eos_token_id, int):
            stop_ids.add(engine.tokenizer.eos_token_id)

        gen_ids: list[int] = []
        t_dec0 = time.perf_counter()
        with torch.inference_mode():
            nxt = int(engine.lm_head(last_hidden)[0].argmax(dim=-1).item())
            for _ in range(20):
                if cancel_event.is_set():
                    engine.rollback_session(s, pre_turn_snap)
                    self._rollback_count += 1
                    return {"cancelled": True}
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
                s.total_tokens_seen += 1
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

        if cancel_event.is_set():
            engine.rollback_session(s, pre_turn_snap)
            self._rollback_count += 1
            return {"cancelled": True}

        # Preserve pre-turn snapshot so a post-turn navigation barge-in can cleanly roll back this turn too
        self._last_completed_snapshot = pre_turn_snap

        tel.decode_ms = round(decode_ms, 2)
        tel.commit_ms = round(commit_ms, 2)
        tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.decode_ms + tel.commit_ms, 2)
        extras: list[str] = []
        if tel.patch_delta_mode != "dense":
            extras.append(f"delta={tel.patch_delta_mode}({tel.visual_tokens}/{tel.full_visual_tokens})")
        if tel.swa_compacted:
            extras.append("SWA")
        if tel.speculative_vit_hit:
            extras.append("specViT")
        if rollback_ms is not None:
            extras.append(f"rollback={rollback_ms:.2f}ms")
        extra_str = (" | " + " ".join(extras)) if extras else ""
        model_tag = getattr(engine, "model_name", "qwen-hybrid")
        thought = (
            f"[HybridKV({model_tag}) F{tel.frame_idx} | seq={tel.seq_len} tok | DeltaNet={tel.deltanet_mem_mb:.1f}MB "
            f"FullKV={tel.full_attn_kv_mb:.1f}MB | ViT_cos={tel.vis_cos_sim} | inspect={tel.triggered_inspect}{extra_str} | "
            f"{tel.total_ms:.0f}ms] goal='{active_goal}' -> {detail_tag}"
        )
        return {
            "cancelled": False,
            "action": validate_norm1000_action(action),
            "thought": thought,
            "input_tokens": tel.visual_tokens + 32,
            "output_tokens": out_tokens,
        }

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._active_turn is not None:
            raise RuntimeError("HybridKV session is closed or already inferring")
        self._active_turn = req.turn_id
        cancel_event = Event()
        self._active_cancel_event = cancel_event
        if req.user_messages:
            self._corrections.extend(req.user_messages)
            self._corrections = self._corrections[-6:]
        try:
            res = await self.owner.run_gpu(self._step_unified_sync, req, cancel_event)
            if res.get("cancelled") or self._active_turn != req.turn_id or self._closed:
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
            if self._active_cancel_event is cancel_event:
                self._active_cancel_event = None
            self._schedule_speculative_encode()

    async def cancel(self, turn_id: str) -> None:
        self._interrupted_count += 1
        self._pending_bargein_note = True
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._active_turn == turn_id:
            self._active_turn = None

    async def close(self) -> None:
        self._closed = True
        self._active_turn = None
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._encode_task is not None and not self._encode_task.done():
            self._encode_task.cancel()
        self._kv_session = None
        self._last_completed_snapshot = None
        self._vis_cache.clear()
        self._pending_encode = None
        self._latest_frame = None
