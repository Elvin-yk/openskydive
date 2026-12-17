"""60Hz dual-arm R1 Lite controller driven strictly by pure-vision 2D->3D grasp targets (Zero-Oracle)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .protocol import ActionCommand, ArmPhase, BlockColor, TargetZone, TimelineArmSpan


@dataclass
class LocalFsmEvent:
    kind: str  # "toast" | "retract_prefetch" | "missed_grasp" | "round_done"
    text: str = ""
    tone: str = "info"
    color: BlockColor | None = None
    completed_zone: TargetZone | None = None


class LocalArmController:
    """Galaxea R1 Lite dual-arm 60Hz controller executing Qwen3.5 pure-vision 2D->3D grasp commands.

    Zero-Oracle design:
    - When ``ActionCommand.visual_target_xy`` is provided (default for Qwen3.5 white-box planner),
      APPROACH / DESCEND / GRASP target ONLY the ray-casted 2D->3D pixel coordinate and crop-PCA yaw
      (never querying ``env.get_block_pos()`` during grasping).
    - Physical grasp success / miss is detected solely by MuJoCo finger-pad contact sensors.
    - Mid-carry REDIRECT smoothly re-routes the arm in mid-air; cross-table transfers use center handoff.
    """

    def __init__(self, env: Any, on_event: Callable[[LocalFsmEvent], None] | None = None) -> None:
        self.env = env
        self.on_event = on_event
        self.active_arm: str = getattr(env, "active_arm", "left")

        self.phase: ArmPhase = ArmPhase.WAITING
        self.active_color: BlockColor | None = None
        self.active_zone: TargetZone | None = None
        self.pending_queue: deque[ActionCommand] = deque()

        self.missed_grasp_count: int = 0
        self.release_count: int = 0

        self._gripper_open: float = float(getattr(env, "gripper_open", 0.044))
        self._gripper_close: float = float(getattr(env, "gripper_close", 0.0205))
        self._table_z: float = float(getattr(env, "table_z", 0.780))

        self._ee_target: np.ndarray = env.home_ee_pos().copy()
        self._gripper_target: float = self._gripper_open
        self._drop_pos: np.ndarray | None = None
        self._handoff_final_zone: TargetZone | None = None
        self._handoff_pickup_xy: tuple[float, float] | None = None
        self._phase_timer_s: float = 0.0
        self._retract_prefetch_fired: bool = False
        self._current_epoch: int = 0

        # Active pure-vision 3D grasp target (x, y, z_center) and yaw
        self._visual_pick_pos: np.ndarray | None = None
        self._target_yaw: float = 0.0
        self.last_visual_target_xy: tuple[float, float] | None = None
        self.last_completed_summary: str = ""

        self._arm_ee: dict[str, np.ndarray] = {
            "left": env.get_arm_ee_pos("left").copy(),
            "right": env.get_arm_ee_pos("right").copy(),
        }
        self._arm_q: dict[str, np.ndarray] = {
            "left": env.get_arm_q6("left").copy(),
            "right": env.get_arm_q6("right").copy(),
        }
        self._arm_grip: dict[str, float] = {
            "left": self._gripper_open,
            "right": self._gripper_open,
        }
        self._arm_yaw: dict[str, float] = {"left": 0.0, "right": 0.0}
        self.arm_spans: list[TimelineArmSpan] = [TimelineArmSpan(phase=ArmPhase.WAITING, start_s=0.0)]

    def _emit(self, event: LocalFsmEvent) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def _set_active_arm(self, side: str) -> None:
        self.active_arm = side
        self.env.active_arm = side

    def _set_phase(self, new_phase: ArmPhase) -> None:
        if new_phase == self.phase:
            return
        now = self.env.sim_time_s
        if self.arm_spans and self.arm_spans[-1].end_s is None:
            self.arm_spans[-1].end_s = now
        self.arm_spans.append(TimelineArmSpan(phase=new_phase, start_s=now))
        self.phase = new_phase
        self._phase_timer_s = 0.0
        cutoff = now - 30.0
        if len(self.arm_spans) > 120:
            self.arm_spans = [s for s in self.arm_spans if (s.end_s is None or s.end_s >= cutoff)]

    @property
    def pending_count(self) -> int:
        return len(self.pending_queue)

    def clear_pending_queue(self) -> None:
        self.pending_queue.clear()

    def pause_now(self) -> None:
        self.pending_queue.clear()
        self._handoff_final_zone = None
        self._handoff_pickup_xy = None
        if self.phase not in (ArmPhase.LIFT, ArmPhase.CARRY, ArmPhase.PLACE, ArmPhase.RELEASE):
            self.active_color = None
            self.active_zone = None
            self._visual_pick_pos = None
            self._set_phase(ArmPhase.WAITING)
            self._ee_target = self.env.home_ee_pos().copy()
            self._gripper_target = self._gripper_open

    def apply_first_command(self, cmd: ActionCommand, epoch: int) -> None:
        if epoch < self._current_epoch:
            return
        self._current_epoch = epoch
        self.pending_queue.clear()

        if cmd.kind == "finish":
            if self.phase in (ArmPhase.WAITING, ArmPhase.IDLE, ArmPhase.RETRACT):
                self._set_phase(ArmPhase.ALL_IN_TRAY)
                self.active_color = None
                self.active_zone = None
                self._visual_pick_pos = None
                self._handoff_final_zone = None
                self._ee_target = self.env.home_ee_pos().copy()
                self._gripper_target = self._gripper_open
            return

        if cmd.kind == "wait":
            if self.phase not in (ArmPhase.LIFT, ArmPhase.CARRY, ArmPhase.PLACE, ArmPhase.RELEASE):
                self._set_phase(ArmPhase.WAITING)
                self._handoff_final_zone = None
                self._ee_target = self.env.home_ee_pos().copy()
                self._gripper_target = self._gripper_open
            return

        if cmd.kind == "redirect" and cmd.zone is not None:
            self._handle_redirect(cmd.zone)
            return

        if cmd.kind == "pick_place" and cmd.color is not None and cmd.zone is not None:
            self._handle_pick_place(cmd)

    def append_queued_command(self, cmd: ActionCommand, epoch: int) -> None:
        if epoch != self._current_epoch:
            return
        if cmd.kind == "pick_place" and cmd.color and cmd.zone:
            effective_zone = self._handoff_final_zone or self.active_zone
            if cmd.color == self.active_color and cmd.zone == effective_zone:
                return
            if not any(q.color == cmd.color and q.zone == cmd.zone for q in self.pending_queue):
                self.pending_queue.append(cmd)

    def _plan_drop_for_active_arm(self, color: BlockColor, zone: TargetZone) -> None:
        direct_slot = self.env.pick_drop_slot(zone, exclude_color=color)
        if self.env.can_arm_reach(self.active_arm, direct_slot[:2]):
            self._drop_pos = direct_slot
            self._handoff_final_zone = None
            self._handoff_pickup_xy = None
        else:
            handover = self.env.pick_handover_slot(exclude_color=color)
            self._drop_pos = handover
            self._handoff_final_zone = zone
            self._handoff_pickup_xy = (float(handover[0]), float(handover[1]))

    def _handle_redirect(self, new_zone: TargetZone) -> None:
        held = self.env.detect_held_block() or (
            self.active_color if self.phase in (ArmPhase.LIFT, ArmPhase.CARRY, ArmPhase.PLACE) else None
        )
        old_zone = self._handoff_final_zone or self.active_zone
        if held is not None and old_zone is not None and old_zone != new_zone:
            self.active_color = held
            self.active_zone = new_zone
            self._plan_drop_for_active_arm(held, new_zone)
            if self.phase == ArmPhase.PLACE:
                self._set_phase(ArmPhase.CARRY)
            msg = f"夹持中改向 {old_zone.zh_name} → {new_zone.zh_name}"
            if self._handoff_final_zone is not None:
                arm_zh = "左臂" if self.active_arm == "left" else "右臂"
                msg = f"改向 {new_zone.zh_name} · {arm_zh}中区接力"
            self._emit(LocalFsmEvent(kind="toast", text=msg, tone="info", color=held))

    def _handle_pick_place(self, cmd: ActionCommand) -> None:
        assert cmd.color is not None and cmd.zone is not None
        color, zone = cmd.color, cmd.zone

        if self.phase in (ArmPhase.LIFT, ArmPhase.CARRY, ArmPhase.PLACE):
            held = self.env.detect_held_block() or self.active_color
            if held == color:
                effective_zone = self._handoff_final_zone or self.active_zone
                if effective_zone != zone:
                    self._handle_redirect(zone)
                return
            self.pending_queue.appendleft(cmd)
            return

        if self.phase in (ArmPhase.APPROACH, ArmPhase.DESCEND):
            old_color = self.active_color
            self._start_new_pick(cmd)
            if old_color is not None and old_color != color:
                self._emit(
                    LocalFsmEvent(
                        kind="toast",
                        text=f"视觉切换目标 {old_color.zh_short} → {color.zh_short}",
                        tone="info",
                        color=color,
                    )
                )
            return

        if self.phase in (ArmPhase.IDLE, ArmPhase.WAITING, ArmPhase.ROUND_DONE, ArmPhase.ALL_IN_TRAY, ArmPhase.RETRACT):
            self._start_new_pick(cmd)

    def _choose_arm_and_drop(self, color: BlockColor, zone: TargetZone, pick_xy: np.ndarray) -> None:
        direct_slot = self.env.pick_drop_slot(zone, exclude_color=color)
        preferred = "left" if zone == TargetZone.LEFT_ZONE else ("right" if zone == TargetZone.RIGHT_TRAY else self.env.choose_arm_for_point(pick_xy))
        other = "right" if preferred == "left" else "left"

        if self.env.can_arm_reach(preferred, pick_xy) and self.env.can_arm_reach(preferred, direct_slot[:2]):
            self._set_active_arm(preferred)
            self._drop_pos = direct_slot
            self._handoff_final_zone = None
            self._handoff_pickup_xy = None
            return

        if self.env.can_arm_reach(other, pick_xy) and self.env.can_arm_reach(other, direct_slot[:2]):
            self._set_active_arm(other)
            self._drop_pos = direct_slot
            self._handoff_final_zone = None
            self._handoff_pickup_xy = None
            return

        near_arm = self.env.choose_arm_for_point(pick_xy)
        self._set_active_arm(near_arm)
        handover = self.env.pick_handover_slot(exclude_color=color)
        self._drop_pos = handover
        self._handoff_final_zone = zone
        self._handoff_pickup_xy = (float(handover[0]), float(handover[1]))
        near_zh = "左臂" if near_arm == "left" else "右臂"
        next_zh = "右臂" if near_arm == "left" else "左臂"
        self._emit(
            LocalFsmEvent(
                kind="toast",
                text=f"{near_zh}中区交接 → {next_zh}放{zone.zh_name}",
                tone="info",
                color=color,
            )
        )

    def _start_new_pick(self, cmd: ActionCommand) -> None:
        assert cmd.color is not None and cmd.zone is not None
        color, zone = cmd.color, cmd.zone
        if cmd.visual_target_xy is not None:
            px, py = float(cmd.visual_target_xy[0]), float(cmd.visual_target_xy[1])
            pick_pos = np.array([px, py, self._table_z + 0.026], dtype=float)
            self._target_yaw = float(cmd.visual_grasp_yaw) if cmd.visual_grasp_yaw is not None else 0.0
            self.last_visual_target_xy = (px, py)
        else:
            # Fallback only for mock/headless tests without a VLM grounder
            bpos = self.env.get_block_pos(color)
            pick_pos = bpos.copy()
            self._target_yaw = 0.0
            self.last_visual_target_xy = (float(bpos[0]), float(bpos[1]))

        self.active_color = color
        self.active_zone = zone
        self._visual_pick_pos = pick_pos
        self._choose_arm_and_drop(color, zone, pick_pos[:2])
        self._retract_prefetch_fired = False
        self._gripper_target = self._gripper_open
        self._ee_target = np.array([pick_pos[0], pick_pos[1], max(self._table_z + 0.145, pick_pos[2] + 0.125)], dtype=float)
        self._set_phase(ArmPhase.APPROACH)

    def _move_single_arm_toward(
        self,
        side: str,
        goal: np.ndarray,
        speed_mps: float,
        dt_s: float,
        gripper: float,
        yaw: float | None = None,
    ) -> float:
        goal = np.asarray(goal, dtype=float)
        cmd_ee = self._arm_ee[side]
        diff_ref = goal - cmd_ee
        dist_ref = float(np.linalg.norm(diff_ref))
        max_step = max(0.004, speed_mps * dt_s)
        if dist_ref <= max_step:
            cmd_ee = goal.copy()
        else:
            cmd_ee = cmd_ee + (diff_ref / dist_ref) * max_step

        min_z = self._table_z - 0.08 if cmd_ee[1] > 0.44 else self._table_z + 0.015
        cmd_ee[2] = max(min_z, cmd_ee[2])

        cur_yaw = self._arm_yaw.get(side, 0.0)
        if yaw is not None:
            dyaw = float(yaw) - cur_yaw
            max_dyaw = 3.2 * dt_s
            cur_yaw = float(yaw) if abs(dyaw) <= max_dyaw else (cur_yaw + float(np.sign(dyaw)) * max_dyaw)
            self._arm_yaw[side] = cur_yaw

        q_des, _ = self.env.ik.solve(
            cmd_ee,
            side=side,
            q_init=self._arm_q[side],
            torso_q=self.env.get_torso_q(),
            yaw=cur_yaw,
            max_iters=45,
        )
        self._arm_ee[side] = cmd_ee
        self._arm_q[side] = q_des
        self._arm_grip[side] = gripper
        self.env.set_arm_targets(side, q_des, gripper)
        return float(np.linalg.norm(goal - self.env.get_arm_ee_pos(side)))

    def _move_ee_toward(self, goal: np.ndarray, speed_mps: float, dt_s: float, yaw: float | None = None) -> float:
        other = "right" if self.active_arm == "left" else "left"
        self._move_single_arm_toward(
            other,
            self.env.home_ee_pos(other),
            self.env.config.move_speed_mps * 0.9,
            dt_s,
            self._gripper_open,
            yaw=0.0,
        )
        return self._move_single_arm_toward(self.active_arm, goal, speed_mps, dt_s, self._gripper_target, yaw=yaw)

    def step(self, dt_s: float) -> None:
        self._phase_timer_s += dt_s
        cfg = self.env.config
        tz = self._table_z

        if self.phase == ArmPhase.WAITING and self.pending_queue:
            nxt = self.pending_queue.popleft()
            if nxt.kind == "pick_place" and nxt.color and nxt.zone:
                self._start_new_pick(nxt)
                self.env.step_physics(dt_s)
                return

        if self.phase in (ArmPhase.IDLE, ArmPhase.WAITING, ArmPhase.ROUND_DONE, ArmPhase.ALL_IN_TRAY):
            self._gripper_target = self._gripper_open
            self._move_ee_toward(self.env.home_ee_pos(), cfg.move_speed_mps * 0.85, dt_s)
            self.env.step_physics(dt_s)
            return

        if self.phase == ArmPhase.APPROACH:
            assert self._visual_pick_pos is not None
            hover = np.array(
                [self._visual_pick_pos[0], self._visual_pick_pos[1], max(tz + 0.145, self._visual_pick_pos[2] + 0.125)],
                dtype=float,
            )
            self._gripper_target = self._gripper_open
            dist = self._move_ee_toward(hover, cfg.move_speed_mps, dt_s, yaw=self._target_yaw)
            if dist < 0.022 or self._phase_timer_s > 1.45:
                self._set_phase(ArmPhase.DESCEND)

        elif self.phase == ArmPhase.DESCEND:
            assert self._visual_pick_pos is not None
            grasp_z = max(float(self.env.min_grasp_z), self._visual_pick_pos[2] + float(self.env.grasp_z_offset))
            grasp_goal = np.array([self._visual_pick_pos[0], self._visual_pick_pos[1], grasp_z], dtype=float)
            self._gripper_target = self._gripper_open
            dist = self._move_ee_toward(grasp_goal, cfg.descend_speed_mps, dt_s, yaw=self._target_yaw)
            if dist < 0.013 or self._phase_timer_s > 1.00:
                self._ee_target = grasp_goal
                self._set_phase(ArmPhase.GRASP)

        elif self.phase == ArmPhase.GRASP:
            self._gripper_target = self._gripper_close
            self._move_ee_toward(self._ee_target, cfg.descend_speed_mps * 0.5, dt_s, yaw=self._target_yaw)
            if self._phase_timer_s >= 0.34:
                self._set_phase(ArmPhase.LIFT)

        elif self.phase == ArmPhase.LIFT:
            assert self.active_color is not None and self.active_zone is not None
            self._gripper_target = self._gripper_close
            lift_goal = np.array([self._ee_target[0], self._ee_target[1], tz + 0.185], dtype=float)
            dist = self._move_ee_toward(lift_goal, cfg.carry_speed_mps, dt_s, yaw=self._target_yaw)
            if dist < 0.025 or self._phase_timer_s > 0.70:
                held = self.env.detect_held_block()
                if held is None:
                    self.missed_grasp_count += 1
                    missed_color = self.active_color
                    self._handoff_final_zone = None
                    self._handoff_pickup_xy = None
                    self._gripper_target = self._gripper_open
                    self._set_phase(ArmPhase.WAITING)
                    self._emit(
                        LocalFsmEvent(
                            kind="missed_grasp",
                            text="物理抓空 · 触发千问纯视觉重定位",
                            tone="warn",
                            color=missed_color,
                        )
                    )
                else:
                    self.active_color = held
                    if self._drop_pos is None:
                        self._plan_drop_for_active_arm(held, self._handoff_final_zone or self.active_zone)
                    self._set_phase(ArmPhase.CARRY)

        elif self.phase == ArmPhase.CARRY:
            assert self.active_color is not None and self.active_zone is not None
            if self._drop_pos is None:
                self._plan_drop_for_active_arm(self.active_color, self._handoff_final_zone or self.active_zone)
            self._gripper_target = self._gripper_close
            carry_goal = np.array([self._drop_pos[0], self._drop_pos[1], tz + 0.180], dtype=float)
            dist = self._move_ee_toward(carry_goal, cfg.carry_speed_mps, dt_s)
            if dist < 0.022 or self._phase_timer_s > 1.60:
                self._set_phase(ArmPhase.PLACE)

        elif self.phase == ArmPhase.PLACE:
            assert self._drop_pos is not None
            self._gripper_target = self._gripper_close
            is_bin_drop = bool(self._drop_pos[1] > 0.44)
            if is_bin_drop:
                place_goal = np.array([self._drop_pos[0], self._drop_pos[1], float(self._drop_pos[2])], dtype=float)
                place_yaw = 0.0
            else:
                place_z = max(float(self.env.min_place_z), self._drop_pos[2] + float(self.env.place_z_offset))
                place_goal = np.array([self._drop_pos[0], self._drop_pos[1], place_z], dtype=float)
                place_yaw = 0.0
            dist = self._move_ee_toward(place_goal, cfg.descend_speed_mps, dt_s, yaw=place_yaw)
            if dist < 0.016 or self._phase_timer_s > 0.90:
                self._ee_target = place_goal
                self._target_yaw = place_yaw
                self._set_phase(ArmPhase.RELEASE)

        elif self.phase == ArmPhase.RELEASE:
            self._gripper_target = self._gripper_open
            self._move_ee_toward(self._ee_target, cfg.descend_speed_mps * 0.4, dt_s, yaw=self._target_yaw)
            if self._phase_timer_s >= 0.28:
                self.release_count += 1
                if self._handoff_final_zone is None and self.active_color and self.active_zone:
                    self.last_completed_summary = f"placed {self.active_color.value} into {self.active_zone.value}"
                self._retract_prefetch_fired = False
                self._set_phase(ArmPhase.RETRACT)

        elif self.phase == ArmPhase.RETRACT:
            self._gripper_target = self._gripper_open
            retract_goal = np.array([self._ee_target[0], self._ee_target[1], tz + 0.205], dtype=float)
            dist = self._move_ee_toward(retract_goal, cfg.move_speed_mps, dt_s)

            if (
                self._handoff_final_zone is None
                and not self._retract_prefetch_fired
                and self._phase_timer_s >= 0.14
                and len(self.pending_queue) == 0
            ):
                self._retract_prefetch_fired = True
                self._emit(LocalFsmEvent(kind="retract_prefetch", color=self.active_color, completed_zone=self.active_zone))

            if dist < 0.026 or self._phase_timer_s > 0.55:
                if self._handoff_final_zone is not None and self.active_color is not None and self._handoff_pickup_xy is not None:
                    final_zone = self._handoff_final_zone
                    handoff_color = self.active_color
                    hx, hy = self._handoff_pickup_xy
                    self._handoff_final_zone = None
                    self._handoff_pickup_xy = None
                    # Second arm picks from the known center handover slot (no oracle needed)
                    self._start_new_pick(
                        ActionCommand(
                            kind="pick_place",
                            color=handoff_color,
                            zone=final_zone,
                            visual_target_xy=(hx, hy),
                            visual_grasp_yaw=0.0,
                        )
                    )
                    self.env.step_physics(dt_s)
                    return

                if self.pending_queue:
                    nxt = self.pending_queue.popleft()
                    if nxt.kind == "pick_place" and nxt.color and nxt.zone:
                        self._start_new_pick(nxt)
                        self.env.step_physics(dt_s)
                        return
                self._set_phase(ArmPhase.WAITING)

        self.env.step_physics(dt_s)
