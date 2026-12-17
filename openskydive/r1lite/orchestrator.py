"""Full-duplex 60Hz R1 Lite orchestrator powered by White-Box Qwen3.5 HybridCache + Atomic Rollback."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .env import R1LiteTabletopEnv
from .fsm import LocalArmController, LocalFsmEvent
from .protocol import (
    ActionCommand,
    ArmPhase,
    BlockColor,
    HudState,
    RequestRecord,
    RequestStatus,
    SceneSnapshot,
    TargetZone,
    ToastMessage,
    TriggerReason,
)


class QwenR1LiteOrchestrator:
    """Decouples 60Hz R1 Lite dual-arm control from white-box Qwen3.5 HybridCache pure-vision planning."""

    def __init__(self, env: R1LiteTabletopEnv, planner: Any) -> None:
        self.env = env
        self.planner = planner
        self.controller = LocalArmController(env, on_event=self._on_local_event)

        self.instruction: str = env.default_instruction
        self._instruction_changed_until_s: float = -1.0
        self.instruction_change_count: int = 0
        self.external_move_count: int = 0
        self.cancelled_plan_count: int = 0

        self._req_counter: int = 0
        self._epoch: int = 0
        self._inflight_task: asyncio.Task | None = None
        self._inflight_record: RequestRecord | None = None

        self.active_request: RequestRecord | None = None
        self.request_history: list[RequestRecord] = []
        self.toasts: list[ToastMessage] = []

        self._disturbance_origin_px: tuple[float, float] | None = None
        self._disturbance_origin_until_s: float = -1.0
        self._pending_retrigger: tuple[TriggerReason, bool] | None = None
        self._last_plan_finish_s: float = 0.0
        self._latest_snapshot: SceneSnapshot = self.env.capture_snapshot(render=False)
        self._paused: bool = False

    def _add_toast(self, text: str, position: str = "top_left", tone: str = "info", duration_s: float = 2.6) -> None:
        now = self.env.sim_time_s
        same = [t for t in self.toasts if t.position == position and now - t.created_s < t.duration_s]
        other = [t for t in self.toasts if t.position != position and now - t.created_s < t.duration_s]
        same.append(ToastMessage(text=text, position=position, tone=tone, created_s=now, duration_s=duration_s))  # type: ignore[arg-type]
        self.toasts = other + same[-2:]

    def _active_toasts(self) -> list[ToastMessage]:
        now = self.env.sim_time_s
        self.toasts = [t for t in self.toasts if now - t.created_s < t.duration_s]
        return list(self.toasts)

    def _on_local_event(self, event: LocalFsmEvent) -> None:
        if event.kind == "toast" and event.text:
            self._add_toast(event.text, position="top_left", tone=event.tone)
        elif event.kind == "retract_prefetch":
            if not self._paused and (self._inflight_task is None or self._inflight_task.done()):
                self._pending_retrigger = (TriggerReason.RETRACT_PREFETCH, False)
        elif event.kind == "missed_grasp":
            self._add_toast(event.text or "抓空 · 触发 1M 高清纯视觉重定位", position="top_left", tone="warn", duration_s=3.0)
            self._pending_retrigger = (TriggerReason.REPLAN, True)  # Force 1M high-res inspect on retry!

    def set_instruction(self, text: str, count_as_change: bool = True, *, barge_in: bool = False) -> None:
        self._paused = False
        self.instruction = text.strip()
        if count_as_change:
            self.instruction_change_count += 1
            self._instruction_changed_until_s = self.env.sim_time_s + 2.4
            self.controller.clear_pending_queue()
            had_inflight = self.cancel_inflight_plan(as_cancelled=True, rollback_cache=True, reason="new instruction")
            if barge_in and not had_inflight:
                rb_ms = self.planner.rollback_on_barge_in("voice barge-in")
                self._add_toast(f"语音打断 · HybridCache 原子回滚 ({rb_ms:.2f} ms)", position="top_center", tone="warn", duration_s=2.6)
            self.trigger_plan(
                TriggerReason.BARGE_IN if barge_in else TriggerReason.INSTRUCTION_CHANGE,
                interrupt_inflight=True,
                external_marker=True,
            )
        else:
            self.trigger_plan(TriggerReason.INITIAL, interrupt_inflight=True, external_marker=False)

    def pause_and_stop(self, reason: str = "语音急停") -> float:
        """Instant full-duplex stop: cancel in-flight GPU turn, roll back DeltaNet+KV, pause arms."""
        self._paused = True
        self.cancel_inflight_plan(as_cancelled=True, rollback_cache=False, reason=reason)
        rb_ms = self.planner.rollback_on_barge_in(reason)
        self.controller.pause_now()
        self.instruction = "已急停暂停，等待新指令"
        self._instruction_changed_until_s = self.env.sim_time_s + 2.4
        self._add_toast(f"{reason} · HybridCache 回滚 ({rb_ms:.2f} ms)", position="top_center", tone="warn", duration_s=2.8)
        return rb_ms

    def disturb_move_block(self, color: BlockColor, target_xy: tuple[float, float], force_replan: bool = False) -> float:
        dist_cm, old_px = self.env.displace_block(color, target_xy)
        self.external_move_count += 1
        self._disturbance_origin_px = old_px
        self._disturbance_origin_until_s = self.env.sim_time_s + 2.0
        self._add_toast(f"外部移物 {color.zh_short} {dist_cm:.1f} cm", position="top_right", tone="warn", duration_s=2.6)
        if not self._paused and (force_replan or dist_cm >= self.env.config.disturbance_replan_cm or self.controller.active_color == color):
            self.trigger_plan(TriggerReason.TARGET_MOVED, interrupt_inflight=True, external_marker=True)
        return dist_cm

    def disturb_hide_block(self, color: BlockColor) -> None:
        old_px = self.env.hide_block(color)
        self.external_move_count += 1
        self._disturbance_origin_px = old_px
        self._disturbance_origin_until_s = self.env.sim_time_s + 1.8
        self._add_toast(f"移出视野 {color.zh_short}", position="top_right", tone="warn", duration_s=2.6)
        self.controller.clear_pending_queue()
        if not self._paused:
            self.trigger_plan(TriggerReason.TARGET_DISAPPEARED, interrupt_inflight=True, external_marker=True)

    def disturb_restore_block(self, color: BlockColor, xy: tuple[float, float]) -> None:
        self.env.restore_block(color, xy)
        self._add_toast(f"放回桌面 {color.zh_short}", position="top_right", tone="info", duration_s=2.6)
        if not self._paused:
            self.trigger_plan(TriggerReason.TARGET_REAPPEARED, interrupt_inflight=True, external_marker=True)

    def cancel_inflight_plan(self, as_cancelled: bool = True, rollback_cache: bool = True, reason: str = "cancel") -> bool:
        if self._inflight_task is None or self._inflight_task.done():
            return False
        rec = self._inflight_record
        if rec is not None and rec.status in (RequestStatus.WAITING, RequestStatus.STREAMING):
            rec.status = RequestStatus.CANCELLED if as_cancelled else RequestStatus.INTERRUPTED
            rec.end_time_s = self.env.sim_time_s
            rec.rolled_back = rollback_cache
            self.cancelled_plan_count += 1
        self._inflight_task.cancel()
        self._inflight_task = None
        self._inflight_record = None
        if rollback_cache:
            self.planner.rollback_on_barge_in(reason)
        return True

    def trigger_plan(
        self,
        trigger: TriggerReason,
        interrupt_inflight: bool = True,
        external_marker: bool = False,
        force_highres_inspect: bool = False,
    ) -> RequestRecord:
        if interrupt_inflight and self._inflight_task is not None and not self._inflight_task.done():
            self.cancel_inflight_plan(
                as_cancelled=(trigger in (TriggerReason.INSTRUCTION_CHANGE, TriggerReason.BARGE_IN)),
                rollback_cache=True,
                reason=trigger.value,
            )

        self._req_counter += 1
        self._epoch += 1
        req_id = self._req_counter
        epoch = self._epoch
        now_s = self.env.sim_time_s

        rec = RequestRecord(
            req_id=req_id,
            epoch=epoch,
            trigger=trigger,
            start_time_s=now_s,
            status=RequestStatus.STREAMING,
            has_external_trigger_marker=external_marker,
        )
        self.active_request = rec
        self._inflight_record = rec
        self.request_history.append(rec)

        # Render dedicated overhead pure-vision RGB frame on the main sim thread (EGL-safe!)
        top_rgb = self.env.render_rgb_camera(self.env.config.planner_camera_name).copy()
        instr_copy = self.instruction
        phase_copy = self.controller.phase
        held_copy = self.env.detect_held_block()
        completed_copy = self.controller.last_completed_summary

        async def _runner() -> None:
            try:
                cmd, raw_text, timings = await self.planner.plan(
                    top_rgb=top_rgb,
                    instruction=instr_copy,
                    trigger=trigger,
                    arm_phase=phase_copy,
                    held_color=held_copy,
                    last_completed=completed_copy,
                    env=self.env,
                    force_highres_inspect=force_highres_inspect,
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:  # noqa: BLE001
                if rec.status not in (RequestStatus.CANCELLED, RequestStatus.INTERRUPTED):
                    rec.status = RequestStatus.INTERRUPTED
                    rec.end_time_s = self.env.sim_time_s
                    rec.raw_text = f"ERROR: {exc}"
                    self._add_toast(f"千问推理异常: {type(exc).__name__}", position="top_left", tone="warn")
                return

            if epoch != self._epoch or rec.status in (RequestStatus.CANCELLED, RequestStatus.INTERRUPTED):
                return

            rec.commands = [cmd]
            rec.raw_text = raw_text
            rec.decide_ms = timings.get("decide_ms")
            rec.ground_ms = timings.get("ground_ms")
            rec.total_ms = timings.get("total_ms")
            rec.first_tool_time_s = self.env.sim_time_s
            rec.end_time_s = self.env.sim_time_s
            rec.status = RequestStatus.COMPLETED
            rec.inspect_triggered = cmd.inspect_triggered
            rec.vision_err_cm = cmd.vision_err_cm
            self._last_plan_finish_s = self.env.sim_time_s

            self.controller.apply_first_command(cmd, epoch=epoch)
            if cmd.kind == "pick_place" and cmd.color and cmd.vision_err_cm is not None:
                tag = "1M高清" if cmd.inspect_triggered else "262K"
                self._add_toast(
                    f"千问纯视觉锁定 {cmd.color.zh_short} ({tag} · {cmd.vision_err_cm:.1f} cm)",
                    position="top_left",
                    tone="info",
                    duration_s=2.4,
                )
            elif cmd.kind == "finish":
                self._add_toast("千问纯视觉确认 · 清理任务完成", position="top_center", tone="success", duration_s=4.5)

        self._inflight_task = asyncio.create_task(_runner())
        return rec

    def _project_vision_crosshair(self) -> tuple[float, float] | None:
        xy = self.planner.telemetry.visual_target_xy
        if xy is None:
            return None
        return self.env.project_world_to_pixel((xy[0], xy[1], self.env.table_z + 0.030))

    def build_hud_state(self, render_scene: bool = True) -> HudState:
        snap = self.env.capture_snapshot(render=render_scene)
        self._latest_snapshot = snap
        now = self.env.sim_time_s
        window_start = max(0.0, now - 8.5)
        planner_spans = [r for r in self.request_history if (r.end_time_s is None or r.end_time_s >= window_start)]
        arm_spans = [s for s in self.controller.arm_spans if (s.end_s is None or s.end_s >= window_start)]
        disturb_px = self._disturbance_origin_px if now <= self._disturbance_origin_until_s else None

        return HudState(
            sim_time_s=now,
            model_name=self.planner.telemetry.model_name,
            instruction=self.instruction,
            instruction_changed_active=(now <= self._instruction_changed_until_s),
            arm_phase=self.controller.phase,
            active_task_color=self.controller.active_color,
            active_task_zone=self.controller.active_zone,
            pending_count=self.controller.pending_count,
            missed_grasp_count=self.controller.missed_grasp_count,
            release_count=self.controller.release_count,
            instruction_change_count=self.instruction_change_count,
            external_move_count=self.external_move_count,
            cancelled_plan_count=self.cancelled_plan_count,
            active_request=self.active_request,
            recent_requests=list(reversed(self.request_history[-4:])),
            planner_spans=planner_spans,
            arm_spans=arm_spans,
            toasts=self._active_toasts(),
            target_color_overlay=self.controller.active_color,
            target_disturbance_origin_px=disturb_px,
            vision_crosshair_px=self._project_vision_crosshair(),
            hybrid_telemetry=self.planner.telemetry,
            snapshot=snap,
        )

    async def step_tick(self, dt_s: float, emit_frame: bool = False) -> HudState | None:
        if self._pending_retrigger is not None:
            reason, hi_res = self._pending_retrigger
            self._pending_retrigger = None
            interrupt = reason in (TriggerReason.REPLAN, TriggerReason.TARGET_DISAPPEARED)
            self.trigger_plan(reason, interrupt_inflight=interrupt, external_marker=interrupt, force_highres_inspect=hi_res)

        self.controller.step(dt_s)

        if (
            not self._paused
            and self.controller.phase == ArmPhase.WAITING
            and self.controller.pending_count == 0
            and (self._inflight_task is None or self._inflight_task.done())
            and self.env.sim_time_s - self._last_plan_finish_s >= 0.85
            and self.request_history
            and self.planner.telemetry.last_action_dsl not in ("FINISH", "WAIT")
        ):
            self._last_plan_finish_s = self.env.sim_time_s
            self.trigger_plan(TriggerReason.REPLAN, interrupt_inflight=False, external_marker=False)

        await asyncio.sleep(0)
        if emit_frame:
            return self.build_hud_state(render_scene=True)
        return None

    def reset_all(self) -> None:
        self.cancel_inflight_plan(as_cancelled=True, rollback_cache=False, reason="reset")
        self.env.reset()
        self.controller = LocalArmController(self.env, on_event=self._on_local_event)
        self.planner.reset_session()
        self.instruction = self.env.default_instruction
        self._instruction_changed_until_s = -1.0
        self.instruction_change_count = 0
        self.external_move_count = 0
        self.cancelled_plan_count = 0
        self.active_request = None
        self.request_history.clear()
        self.toasts.clear()
        self._pending_retrigger = None
        self._last_plan_finish_s = 0.0
        self._paused = False
