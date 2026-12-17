"""White-box Qwen3.5 Cross-Frame HybridCache Planner + Pure-Vision 2D->3D Grounder for R1 Lite.

Directly builds on ``openskydive.gateway.qwen_hybrid_kv.QwenHybridKVEngine``:
  1. Zero-Oracle visual planning: observes ONLY raw ``top_cam`` RGB pixels + user instruction +
     robot proprioception (NO bottle coordinate or zone hints ever fed to the model).
  2. Pure-vision 2D->3D grounding: runs ``localize_with_uncertainty`` on ``top_cam`` (262K cruise,
     auto-escalating to 1M high-res inspect on low confidence or post-miss retry), unprojects the
     predicted pixel through MuJoCo's camera matrix to 3D table XY, and estimates bottle grasp yaw
     from the local RGB crop PCA.
  3. Microsecond transactional rollback: snapshots BOTH 24-layer DeltaNet recurrent states AND
     8-layer Full-Attention KV before every turn; voice barge-in ("哦不对" / "停") atomically
     rolls back cancelled state (<1 ms) so retracted turns never poison subsequent vision frames.
  4. Bounded O(1) Hybrid SWA: compacts 8 Full-Attention layers while preserving continuous
     24-layer DeltaNet state when context approaches ``max_kv_tokens``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import math
from threading import Lock
import time
from typing import Any

import numpy as np
from PIL import Image

from .env import R1LiteTabletopEnv
from .protocol import (
    ActionCommand,
    ArmPhase,
    BlockColor,
    HybridTelemetrySnapshot,
    TargetZone,
    TriggerReason,
    parse_action_line,
)

logger = logging.getLogger("openskydive.r1lite.qwen_planner")


R1LITE_PURE_VISION_SYSTEM_PROMPT = (
    "You are a pure-vision real-time tabletop manipulation planner controlling a dual-arm Galaxea R1 Lite robot.\n"
    "You observe ONLY a top-down RGB camera image of the white plaid table (NO text coordinates are given).\n"
    "Workspace layout:\n"
    "- `red`: clear plastic water bottle with a RED cap.\n"
    "- `green`: GREEN lime beverage bottle.\n"
    "- `left_zone`: dark green trash bin on the LEFT side (above/left edge of the table).\n"
    "- `right_tray`: RIGHT side of the white table.\n"
    "Output EXACTLY ONE compact command line:\n"
    "- PICK_PLACE red left_zone\n"
    "- PICK_PLACE red right_tray\n"
    "- PICK_PLACE green left_zone\n"
    "- PICK_PLACE green right_tray\n"
    "- REDIRECT left_zone\n"
    "- REDIRECT right_tray\n"
    "- WAIT\n"
    "- FINISH\n"
    "CRITICAL RULES:\n"
    "1. Inspect ONLY the CURRENT top-down image to see which bottles (`red` and/or `green`) are STILL on the white table.\n"
    "2. If a requested bottle is NO LONGER in the middle of the white table (already placed in left_zone or right_tray), "
    "DO NOT pick it again — pick the next remaining requested bottle, or output FINISH if all requested bottles are already placed.\n"
    "3. If the user self-corrects (e.g. '哦不对，把青柠瓶放右边'), IGNORE the retracted part and execute ONLY the corrected final intent.\n"
    "4. If the robot is currently holding a bottle (`holding=red` or `holding=green`) and the user redirects its destination, output REDIRECT <zone>.\n"
    "5. If the user says '停'/'哦不对'/'等等' without giving a new target, output WAIT.\n"
    "6. Output ONLY the single command line with no extra commentary."
)


@dataclass
class _FallbackSnapshot:
    seq_len: int
    pos_cursor: int
    frame_count: int
    last_action_str: str
    pending_commit_ids: list[int]
    layer_states: list[dict[str, Any]]


def _clone_container(obj: Any) -> Any:
    import torch

    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_container(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_container(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_container(v) for v in obj)
    return obj


def _restore_container(layer: Any, attr: str, saved: Any) -> None:
    if saved is None or not hasattr(layer, attr):
        return
    cur = getattr(layer, attr)
    import torch

    if torch.is_tensor(cur) and torch.is_tensor(saved) and cur.shape == saved.shape:
        cur.copy_(saved)
        return
    if isinstance(cur, dict) and isinstance(saved, dict):
        cur.clear()
        for k, v in saved.items():
            cur[k] = _clone_container(v)
        return
    setattr(layer, attr, _clone_container(saved))


class QwenR1LitePlanner:
    """Thread-safe white-box Qwen3.5 HybridCache planner + 2D->3D grounder for Galaxea R1 Lite."""

    def __init__(
        self,
        model_dir: str,
        *,
        cruise_pixels: int = 262144,
        inspect_pixels: int = 1048576,
        max_kv_tokens: int = 12288,
        swa_keep_tail_tokens: int = 4096,
        device: str = "cuda",
    ) -> None:
        self.model_dir = model_dir
        self.cruise_pixels = int(cruise_pixels)
        self.inspect_pixels = int(inspect_pixels)
        self.max_kv_tokens = int(max_kv_tokens)
        self.swa_keep_tail_tokens = int(swa_keep_tail_tokens)
        self.device = device

        self._lock = Lock()
        self._engine: Any = None
        self._session: Any = None
        self._system_prefix_len: int = 0
        self._last_clean_snapshot: Any = None
        self._pending_bargein_note: str = ""
        self._triton_fla_enabled: bool = False
        self._model_short_name: str = model_dir.rstrip("/").split("/")[-1] or "Qwen3.5-4B"

        self.telemetry = HybridTelemetrySnapshot(
            model_name=f"{self._model_short_name} (白盒 HybridCache)",
            pure_vision=True,
        )

    def preload(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> Any:
        if self._engine is not None:
            return self._engine
        import torch
        from openskydive.gateway import qwen_hybrid_kv as qhk

        # Activate Stage 8 Triton FLA conv1d/DeltaNet bridge automatically when available
        if hasattr(qhk, "enable_fla_triton_conv1d_kernels"):
            try:
                res = qhk.enable_fla_triton_conv1d_kernels()
                self._triton_fla_enabled = bool(res and any(res.values()))
            except Exception as exc:  # noqa: BLE001
                logger.warning("FLA Triton kernel bridge skipped: %s", exc)

        self._engine = qhk.QwenHybridKVEngine(
            self.model_dir,
            cruise_pixels=self.cruise_pixels,
            inspect_pixels=self.inspect_pixels,
            dtype=torch.bfloat16,
            use_vision_graph=True,
            device=self.device,
        )
        self.telemetry.linear_layers = int(self._engine.num_linear_layers)
        self.telemetry.full_layers = int(self._engine.num_full_layers)
        self.telemetry.triton_fla_enabled = self._triton_fla_enabled
        self._init_fresh_session_locked()
        return self._engine

    def _init_fresh_session_locked(self) -> None:
        assert self._engine is not None
        self._session = self._engine.init_session(
            "Galaxea R1 Lite tabletop bottle cleanup",
            system_prompt=R1LITE_PURE_VISION_SYSTEM_PROMPT,
        )
        self._system_prefix_len = int(self._session.seq_len)
        self._last_clean_snapshot = self._snapshot_locked()
        self._update_cache_mem_locked()

    def _snapshot_locked(self) -> Any:
        if self._engine is None or self._session is None:
            return None
        if hasattr(self._engine, "snapshot_session"):
            return self._engine.snapshot_session(self._session)
        s = self._session
        cache = s.cache
        layer_states: list[dict[str, Any]] = []
        if cache is not None and hasattr(cache, "layers"):
            for kind, layer in zip(self._engine.layer_types, cache.layers):
                if kind == "linear_attention":
                    layer_states.append(
                        {
                            "kind": "linear",
                            "conv_states": _clone_container(getattr(layer, "conv_states", None)),
                            "conv_state": _clone_container(getattr(layer, "conv_state", None)),
                            "recurrent_states": _clone_container(getattr(layer, "recurrent_states", None)),
                            "recurrent_state": _clone_container(getattr(layer, "recurrent_state", None)),
                        }
                    )
                else:
                    k = getattr(layer, "keys", None)
                    kv_len = int(k.shape[-2]) if k is not None else 0
                    layer_states.append({"kind": "full", "kv_len": kv_len})
        return _FallbackSnapshot(
            seq_len=int(s.seq_len),
            pos_cursor=int(s.pos_cursor),
            frame_count=int(s.frame_count),
            last_action_str=str(s.last_action_str),
            pending_commit_ids=list(s.pending_commit_ids),
            layer_states=layer_states,
        )

    def _rollback_locked(self, snap: Any) -> float:
        if self._engine is None or self._session is None or snap is None:
            return 0.0
        if hasattr(self._engine, "rollback_session"):
            return float(self._engine.rollback_session(self._session, snap))
        t0 = time.perf_counter()
        s = self._session
        cache = s.cache
        if cache is not None and hasattr(cache, "layers"):
            for layer, st in zip(cache.layers, snap.layer_states):
                if st["kind"] == "linear":
                    _restore_container(layer, "conv_states", st["conv_states"])
                    _restore_container(layer, "conv_state", st["conv_state"])
                    _restore_container(layer, "recurrent_states", st["recurrent_states"])
                    _restore_container(layer, "recurrent_state", st["recurrent_state"])
                else:
                    kv_len = int(st["kv_len"])
                    k = getattr(layer, "keys", None)
                    v = getattr(layer, "values", None)
                    if k is not None and int(k.shape[-2]) > kv_len:
                        layer.keys = k[..., :kv_len, :].contiguous()
                    if v is not None and int(v.shape[-2]) > kv_len:
                        layer.values = v[..., :kv_len, :].contiguous()
        s.seq_len = int(snap.seq_len)
        s.pos_cursor = int(snap.pos_cursor)
        s.frame_count = int(snap.frame_count)
        s.last_action_str = str(snap.last_action_str)
        s.pending_commit_ids = list(snap.pending_commit_ids)
        return (time.perf_counter() - t0) * 1000.0

    def _maybe_compact_swa_locked(self) -> None:
        if self._engine is None or self._session is None:
            return
        if self._session.seq_len < self.max_kv_tokens:
            return
        if hasattr(self._engine, "compact_full_attn_kv"):
            try:
                self._engine.compact_full_attn_kv(
                    self._session,
                    sink_tokens=self._system_prefix_len,
                    window_tokens=self.swa_keep_tail_tokens,
                )
                self.telemetry.swa_compact_count += 1
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("compact_full_attn_kv failed, falling back to manual SWA trim: %s", exc)
        # Fallback bounded Hybrid SWA: keep system sink + recent tail on 8 Full-Attn layers,
        # while keeping 24 DeltaNet layers continuous O(1)!
        import torch

        cache = self._session.cache
        sink = max(16, self._system_prefix_len)
        tail = max(1024, self.swa_keep_tail_tokens)
        if cache is not None and hasattr(cache, "layers"):
            for kind, layer in zip(self._engine.layer_types, cache.layers):
                if kind == "full_attention":
                    k = getattr(layer, "keys", None)
                    v = getattr(layer, "values", None)
                    if k is not None and v is not None and int(k.shape[-2]) > sink + tail:
                        layer.keys = torch.cat([k[..., :sink, :], k[..., -tail:, :]], dim=-2).contiguous()
                        layer.values = torch.cat([v[..., :sink, :], v[..., -tail:, :]], dim=-2).contiguous()
        self.telemetry.swa_compact_count += 1

    def _update_cache_mem_locked(self) -> None:
        if self._engine is None or self._session is None:
            return
        from openskydive.gateway.qwen_hybrid_kv import measure_hybrid_cache_memory

        d_mb, f_mb, d_norm = measure_hybrid_cache_memory(self._session.cache, self._engine.layer_types)
        self.telemetry.deltanet_mem_mb = float(d_mb)
        self.telemetry.full_attn_kv_mb = float(f_mb)
        self.telemetry.deltanet_state_norm = float(d_norm)
        self.telemetry.seq_len = int(self._session.seq_len)
        self.telemetry.frame_count = int(self._session.frame_count)

    def reset_session(self) -> None:
        with self._lock:
            self._pending_bargein_note = ""
            if self._engine is not None:
                self._init_fresh_session_locked()
            self.telemetry.rollback_count = 0
            self.telemetry.last_rollback_ms = 0.0
            self.telemetry.swa_compact_count = 0
            self.telemetry.visual_pixel_top_norm1000 = None
            self.telemetry.visual_target_xy = None
            self.telemetry.vision_err_cm = None

    def rollback_on_barge_in(self, reason: str = "user barge-in") -> float:
        """Atomically roll back BOTH DeltaNet + Full-Attn KV to last clean pre-cancelled snapshot."""
        with self._lock:
            rb_ms = 0.0
            if self._last_clean_snapshot is not None and self._session is not None:
                rb_ms = self._rollback_locked(self._last_clean_snapshot)
                self.telemetry.rollback_count += 1
                self.telemetry.last_rollback_ms = rb_ms
                self._update_cache_mem_locked()
            self._pending_bargein_note = f"[BARGE-IN ROLLBACK: previous turn cancelled ({reason})]"
            return rb_ms

    def _plan_sync(
        self,
        *,
        top_rgb: np.ndarray,
        instruction: str,
        trigger: TriggerReason,
        arm_phase: ArmPhase,
        held_color: BlockColor | None,
        last_completed: str,
        env: R1LiteTabletopEnv,
        force_highres_inspect: bool,
    ) -> tuple[ActionCommand, str, dict[str, float]]:
        with self._lock:
            eng = self._ensure_loaded_locked()
            self._maybe_compact_swa_locked()

            # Snapshot clean state BEFORE injecting this turn so voice barge-in can atomically roll back
            self._last_clean_snapshot = self._snapshot_locked()

            barge_part = f" {self._pending_bargein_note}" if self._pending_bargein_note else ""
            self._pending_bargein_note = ""
            completed_part = f" Last completed: {last_completed}." if last_completed else ""
            held_str = held_color.value if held_color is not None else "none"
            # ZERO-ORACLE prompt: NO bottle coordinates, NO bottle zones!
            step_text = (
                f"Trigger: {trigger.value}.{barge_part} "
                f"User command: {instruction}. "
                f"Robot state: phase={arm_phase.name.lower()}, holding={held_str}.{completed_part}"
            )

            img_pil = Image.fromarray(top_rgb).convert("RGB")
            t0 = time.perf_counter()
            raw_text, dec_ms = eng.decide_from_context_text(self._session, img_pil, step_text, max_new_tokens=16)
            decide_ms = (time.perf_counter() - t0) * 1000.0

            # Pull exact per-stage timings from the latest ActivationTelemetry if recorded
            last_tel = self._session.telemetry[-1] if getattr(self._session, "telemetry", None) else None
            vit_ms = float(last_tel.vit_ms) if last_tel is not None else 0.0
            prefill_ms = float(last_tel.prefill_ms) if last_tel is not None else max(0.0, decide_ms - dec_ms)
            vis_tokens = int(last_tel.visual_tokens) if last_tel is not None else 0

            cmd = parse_action_line(raw_text) or ActionCommand(kind="wait")

            ground_ms = 0.0
            inspect_triggered = False
            coord_min_prob: float | None = None
            vis_pixel: tuple[int, int] | None = None
            vis_xy: tuple[float, float] | None = None
            vis_yaw: float | None = None
            err_cm: float | None = None

            # Stage B: Pure-vision 2D pixel grounding -> 3D table ray-cast + crop-PCA grasp yaw!
            if cmd.kind == "pick_place" and cmd.color is not None and cmd.zone is not None:
                budget = self.inspect_pixels if force_highres_inspect else self.cruise_pixels
                pt, unc, g_ms = eng.localize_with_uncertainty(
                    img_pil,
                    cmd.color.visual_description,
                    pixel_budget=budget,
                )
                ground_ms += float(g_ms)
                coord_min_prob = float(unc.get("coord_min_prob", 0.0)) if unc else None
                inspect_triggered = bool(force_highres_inspect)

                # Dynamic white-box uncertainty-triggered 262K -> 1M high-res inspect!
                if not force_highres_inspect and (pt is None or (coord_min_prob is not None and coord_min_prob < 0.08)):
                    pt_hi, unc_hi, g_ms_hi = eng.localize_with_uncertainty(
                        img_pil,
                        cmd.color.visual_description,
                        pixel_budget=self.inspect_pixels,
                    )
                    ground_ms += float(g_ms_hi)
                    inspect_triggered = True
                    if pt_hi is not None:
                        pt = pt_hi
                        coord_min_prob = float(unc_hi.get("coord_min_prob", 0.0)) if unc_hi else coord_min_prob

                if pt is not None:
                    vis_pixel = (int(pt[0]), int(pt[1]))
                    h_img, w_img = top_rgb.shape[:2]
                    u_px = float(pt[0]) / 1000.0 * float(w_img)
                    v_px = float(pt[1]) / 1000.0 * float(h_img)
                    vis_xy = env.unproject_camera_pixel_to_table_xy(
                        env.config.planner_camera_name,
                        u_px,
                        v_px,
                        plane_z=env.table_z + 0.026,
                    )
                    vis_yaw = env.estimate_visual_grasp_yaw(env.config.planner_camera_name, top_rgb, u_px, v_px)
                    # Read-only diagnostic error vs physics center (NEVER fed to model or IK!)
                    if env.is_block_visible(cmd.color):
                        gt = env.get_block_pos(cmd.color)
                        err_cm = float(math.hypot(vis_xy[0] - float(gt[0]), vis_xy[1] - float(gt[1])) * 100.0)

                    cmd = ActionCommand(
                        kind=cmd.kind,
                        color=cmd.color,
                        zone=cmd.zone,
                        visual_target_xy=vis_xy,
                        visual_grasp_yaw=vis_yaw,
                        visual_pixel_norm1000=vis_pixel,
                        vision_err_cm=err_cm,
                        ground_ms=ground_ms,
                        inspect_triggered=inspect_triggered,
                        coord_min_prob=coord_min_prob,
                    )

            total_ms = decide_ms + ground_ms
            self._update_cache_mem_locked()
            self.telemetry.visual_tokens = vis_tokens
            self.telemetry.last_vit_ms = vit_ms
            self.telemetry.last_prefill_ms = prefill_ms
            self.telemetry.last_decode_ms = float(dec_ms)
            self.telemetry.last_ground_ms = ground_ms
            self.telemetry.last_total_ms = total_ms
            self.telemetry.inspect_triggered = inspect_triggered
            self.telemetry.coord_min_prob = coord_min_prob
            self.telemetry.visual_pixel_top_norm1000 = vis_pixel
            self.telemetry.visual_target_xy = vis_xy
            self.telemetry.vision_err_cm = err_cm
            self.telemetry.last_action_dsl = cmd.to_dsl()

            return (
                cmd,
                raw_text,
                {
                    "decide_ms": decide_ms,
                    "ground_ms": ground_ms,
                    "total_ms": total_ms,
                },
            )

    async def plan(
        self,
        *,
        top_rgb: np.ndarray,
        instruction: str,
        trigger: TriggerReason,
        arm_phase: ArmPhase,
        held_color: BlockColor | None,
        last_completed: str,
        env: R1LiteTabletopEnv,
        force_highres_inspect: bool = False,
    ) -> tuple[ActionCommand, str, dict[str, float]]:
        return await asyncio.to_thread(
            self._plan_sync,
            top_rgb=top_rgb,
            instruction=instruction,
            trigger=trigger,
            arm_phase=arm_phase,
            held_color=held_color,
            last_completed=last_completed,
            env=env,
            force_highres_inspect=force_highres_inspect,
        )


class MockQwenR1LitePlanner:
    """Fast GPU-less mock planner with identical telemetry & rollback contract for unit tests."""

    def __init__(self, latency_ms: float = 35.0) -> None:
        self.latency_ms = float(latency_ms)
        self.telemetry = HybridTelemetrySnapshot(
            model_name="Qwen3.5-4B (Mock White-Box)",
            pure_vision=True,
            deltanet_mem_mb=49.5,
            full_attn_kv_mb=15.36,
            deltanet_state_norm=8.1,
            seq_len=512,
        )

    def preload(self) -> None:
        return None

    def reset_session(self) -> None:
        self.telemetry.frame_count = 0
        self.telemetry.seq_len = 512
        self.telemetry.rollback_count = 0
        self.telemetry.visual_pixel_top_norm1000 = None
        self.telemetry.visual_target_xy = None
        self.telemetry.vision_err_cm = None

    def rollback_on_barge_in(self, reason: str = "mock barge-in") -> float:
        del reason
        self.telemetry.rollback_count += 1
        self.telemetry.last_rollback_ms = 0.42
        return 0.42

    async def plan(
        self,
        *,
        top_rgb: np.ndarray,
        instruction: str,
        trigger: TriggerReason,
        arm_phase: ArmPhase,
        held_color: BlockColor | None,
        last_completed: str,
        env: R1LiteTabletopEnv,
        force_highres_inspect: bool = False,
    ) -> tuple[ActionCommand, str, dict[str, float]]:
        del top_rgb, trigger, last_completed
        await asyncio.sleep(self.latency_ms / 1000.0)
        text = instruction.strip()
        if any(k in text for k in ("停", "别动", "等待")):
            cmd = ActionCommand(kind="wait")
        else:
            zone = TargetZone.RIGHT_TRAY if any(k in text for k in ("右", "托盘")) else TargetZone.LEFT_ZONE
            if held_color is not None and arm_phase in (ArmPhase.LIFT, ArmPhase.CARRY, ArmPhase.PLACE):
                cmd = ActionCommand(kind="redirect", zone=zone)
            else:
                want = [BlockColor.GREEN] if ("青柠" in text or "绿" in text) and "红" not in text and "都" not in text else (
                    [BlockColor.RED] if ("红" in text or "水瓶" in text) and "青柠" not in text and "都" not in text else [BlockColor.RED, BlockColor.GREEN]
                )
                chosen = None
                for col in want:
                    if env.is_block_visible(col) and env.classify_zone(env.get_block_pos(col)) != zone:
                        chosen = col
                        break
                if chosen is None:
                    cmd = ActionCommand(kind="finish")
                else:
                    gt = env.get_block_pos(chosen)
                    u, v = env.project_world_to_pixel(gt, camera_name=env.config.planner_camera_name)
                    vis_xy = env.unproject_camera_pixel_to_table_xy(
                        env.config.planner_camera_name, u, v, plane_z=env.table_z + 0.026
                    )
                    cmd = ActionCommand(
                        kind="pick_place",
                        color=chosen,
                        zone=zone,
                        visual_target_xy=vis_xy,
                        visual_grasp_yaw=0.0,
                        visual_pixel_norm1000=(int(u / env.config.viewport_width * 1000), int(v / env.config.viewport_height * 1000)),
                        vision_err_cm=0.5,
                        ground_ms=12.0,
                        inspect_triggered=force_highres_inspect,
                        coord_min_prob=0.92,
                    )
        self.telemetry.frame_count += 1
        self.telemetry.seq_len += 280
        self.telemetry.full_attn_kv_mb = round(7.68 * self.telemetry.frame_count, 2)
        self.telemetry.last_total_ms = self.latency_ms
        self.telemetry.visual_pixel_top_norm1000 = cmd.visual_pixel_norm1000
        self.telemetry.visual_target_xy = cmd.visual_target_xy
        self.telemetry.vision_err_cm = cmd.vision_err_cm
        self.telemetry.last_action_dsl = cmd.to_dsl()
        return cmd, cmd.to_dsl(), {"decide_ms": self.latency_ms, "ground_ms": cmd.ground_ms, "total_ms": self.latency_ms}
