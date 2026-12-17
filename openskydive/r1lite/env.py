"""Galaxea R1 Lite real-time MuJoCo environment with dedicated pure-vision overhead camera ray-casting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from .ik import ArmSide, R1LITE_LEFT_HOME_EE, R1LITE_RIGHT_HOME_EE, R1LITE_TORSO_HOME, R1LiteDualArmIK
from .protocol import BlockColor, SceneSnapshot, TargetZone


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_R1LITE_LAB_XML = REPO_ROOT / "assets" / "robots" / "r1lite" / "r1lite_lab_bottles.xml"
DEFAULT_R1LITE_BLOCKS_XML = REPO_ROOT / "assets" / "robots" / "r1lite" / "r1lite_tabletop.xml"

LAB_TABLE_Z = 0.780
LAB_TRASH_BIN_XY = np.array([0.47, 0.58], dtype=float)
LAB_TRASH_DROP_SLOTS = [
    np.array([0.47, 0.58, 0.725]),
    np.array([0.46, 0.57, 0.725]),
    np.array([0.48, 0.59, 0.725]),
]
LAB_RIGHT_TABLE_SLOTS = [
    np.array([0.47, -0.26, LAB_TABLE_Z + 0.028]),
    np.array([0.56, -0.26, LAB_TABLE_Z + 0.028]),
    np.array([0.47, -0.35, LAB_TABLE_Z + 0.028]),
]
LAB_HANDOVER_SLOTS = [
    np.array([0.49, 0.00, LAB_TABLE_Z + 0.028]),
    np.array([0.44, 0.00, LAB_TABLE_Z + 0.028]),
    np.array([0.55, 0.00, LAB_TABLE_Z + 0.028]),
]

R1LITE_HIDDEN_BLOCK_BASE = np.array([-0.85, 0.0, 0.03], dtype=float)
LAB_BOTTLE_GRIPPER_OPEN = 0.044
LAB_BOTTLE_GRIPPER_CLOSE = 0.0205

CAMERA_PRESETS_LAB: dict[str, dict[str, object]] = {
    "behind_cam": {"label": "后方实拍视角", "mirror": False},
    "overview_cam": {"label": "全景 3/4", "mirror": False},
    "mirror_cam": {"label": "正面镜像", "mirror": True},
    "head_cam": {"label": "头部第一视角", "mirror": False},
    "top_cam": {"label": "桌面俯视(模型视角)", "mirror": False},
}


@dataclass
class R1LiteSimConfig:
    xml_path: str = str(DEFAULT_R1LITE_LAB_XML)
    camera_name: str = "behind_cam"
    planner_camera_name: str = "top_cam"
    viewport_width: int = 800
    viewport_height: int = 506
    control_hz: float = 60.0
    render_fps: float = 30.0
    move_speed_mps: float = 0.42
    descend_speed_mps: float = 0.24
    carry_speed_mps: float = 0.46
    disturbance_replan_cm: float = 4.0


def estimate_bottle_yaw_from_crop(
    rgb: np.ndarray,
    u_px: float,
    v_px: float,
    cam_xmat: np.ndarray,
    *,
    crop_half_px: int = 56,
) -> float:
    """Pure-vision 2D RGB crop PCA to estimate a lying bottle's grasp yaw in world XY (Zero-Oracle).

    Extracts non-background pixels near Qwen's predicted (u, v) on ``top_cam`` (using saturation /
    luminance contrast against the white-and-blue plaid table), finds the major axis in image plane,
    and maps it to world XY via the overhead camera rotation matrix.
    """
    h, w = rgb.shape[:2]
    cx = int(round(np.clip(u_px, 0, w - 1)))
    cy = int(round(np.clip(v_px, 0, h - 1)))
    x0, x1 = max(0, cx - crop_half_px), min(w, cx + crop_half_px + 1)
    y0, y1 = max(0, cy - crop_half_px), min(h, cy + crop_half_px + 1)
    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
        return 0.0

    # Estimate local table background from border ring of the crop
    border = np.concatenate(
        [patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0
    )
    bg_med = np.median(border, axis=0)
    diff = np.linalg.norm(patch - bg_med[None, None, :], axis=-1)
    # Also boost strongly colored bottle cap/label/liquid pixels (red cap / green lime)
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    score = diff + 0.85 * chroma

    # Keep top salient foreground pixels weighted by proximity to Qwen's predicted point
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist2 = ((xx - u_px) ** 2 + (yy - v_px) ** 2).astype(np.float32)
    radial = np.exp(-dist2 / (2.0 * (crop_half_px * 0.55) ** 2))
    weighted = score * radial
    thresh = float(np.percentile(weighted, 82))
    mask = weighted >= max(thresh, 18.0)
    if int(mask.sum()) < 20:
        return 0.0

    pts_u = xx[mask].astype(np.float64)
    pts_v = yy[mask].astype(np.float64)
    wt = weighted[mask].astype(np.float64)
    wt /= wt.sum()
    mu_u = float((pts_u * wt).sum())
    mu_v = float((pts_v * wt).sum())
    du = pts_u - mu_u
    dv = pts_v - mu_v
    cov = np.array(
        [
            [float((wt * du * du).sum()), float((wt * du * dv).sum())],
            [float((wt * du * dv).sum()), float((wt * dv * dv).sum())],
        ],
        dtype=float,
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= 1.25 * max(eigvals[0], 1e-6):
        return 0.0  # roughly circular / upright -> default 0 yaw

    # Major axis in pixel coordinates (du, dv); camera right = +cam_xmat[:,0], camera up = +cam_xmat[:,1] (-dv)
    major_u, major_v = float(eigvecs[0, 1]), float(eigvecs[1, 1])
    world_dir = major_u * cam_xmat[:, 0] - major_v * cam_xmat[:, 1]
    yaw = float(np.arctan2(world_dir[1], world_dir[0]))
    while yaw > 0.5 * np.pi:
        yaw -= np.pi
    while yaw < -0.5 * np.pi:
        yaw += np.pi
    return yaw


class R1LiteTabletopEnv:
    """Galaxea R1 Lite dual-arm MuJoCo environment with independent viewer & pure-vision planner cameras."""

    is_dual_arm: bool = True
    robot_name: str = "Galaxea R1 Lite"

    def __init__(self, config: R1LiteSimConfig | None = None) -> None:
        self.config = config or R1LiteSimConfig()
        xml_path = Path(self.config.xml_path)
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing R1 Lite MuJoCo XML: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.ik = R1LiteDualArmIK(self.model)
        self.is_lab_bottles: bool = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trash_bin") >= 0
        self.scene_kind: str = "lab_bottles" if self.is_lab_bottles else "blocks"

        self.table_z: float = LAB_TABLE_Z
        self.gripper_open: float = LAB_BOTTLE_GRIPPER_OPEN
        self.gripper_close: float = LAB_BOTTLE_GRIPPER_CLOSE
        self.grasp_z_offset: float = 0.002
        self.min_grasp_z: float = LAB_TABLE_Z + 0.023
        self.place_z_offset: float = 0.010
        self.min_place_z: float = LAB_TABLE_Z + 0.030
        self._camera_presets = CAMERA_PRESETS_LAB

        self.torso_qadr = list(self.ik.torso_qadr)
        self.torso_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_torso{i}") for i in (1, 2, 3)
        ]

        self.arm_qadr: dict[ArmSide, list[int]] = self.ik.arm_qadr
        self.arm_act_ids: dict[ArmSide, list[int]] = {}
        self.grip_qadr: dict[ArmSide, tuple[int, int]] = {}
        self.grip_act_ids: dict[ArmSide, tuple[int, int]] = {}
        self.grasp_site_ids: dict[ArmSide, int] = {}
        self.tip_pad_ids: dict[ArmSide, tuple[int, int]] = {}

        for side in ("left", "right"):
            self.arm_act_ids[side] = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{side}_j{i}") for i in range(1, 7)
            ]
            j1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_gripper_finger_joint1")
            j2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_gripper_finger_joint2")
            self.grip_qadr[side] = (int(self.model.jnt_qposadr[j1]), int(self.model.jnt_qposadr[j2]))
            a1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{side}_grip1")
            a2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{side}_grip2")
            self.grip_act_ids[side] = (a1, a2)
            self.grasp_site_ids[side] = self.ik.site_ids[side]
            p1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_tip_pad1")
            p2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_tip_pad2")
            self.tip_pad_ids[side] = (p1, p2)

        self._robot_dof_ids: list[int] = [
            int(self.model.jnt_dofadr[jid])
            for jid in (self.ik.torso_jnt_ids + self.ik.arm_jnt_ids["left"] + self.ik.arm_jnt_ids["right"])
        ]

        self._hidden_colors: set[BlockColor] = set()
        self._ee_trail: deque[tuple[float, float]] = deque(maxlen=45)
        self._renderer: mujoco.Renderer | None = None
        self.sim_time_s: float = 0.0

        self.active_arm: ArmSide = "left"
        self.camera_name: str = self.config.camera_name
        self.cam_id: int = -1
        self._mirror_view: bool = False
        self.set_camera(self.config.camera_name)

        self.active_colors: list[BlockColor] = []
        self.cube_body_ids: dict[BlockColor, int] = {}
        self.cube_geom_ids: dict[BlockColor, int] = {}
        self.cube_qpos_adrs: dict[BlockColor, int] = {}
        self.cube_qvel_adrs: dict[BlockColor, int] = {}
        self._initial_qpos7: dict[BlockColor, np.ndarray] = {}
        for color in BlockColor:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"cube_{color.value}")
            if bid < 0:
                continue
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"cube_{color.value}_geom")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"cube_{color.value}_joint")
            self.active_colors.append(color)
            self.cube_body_ids[color] = bid
            self.cube_geom_ids[color] = gid
            qadr = int(self.model.jnt_qposadr[jid])
            self.cube_qpos_adrs[color] = qadr
            self.cube_qvel_adrs[color] = int(self.model.jnt_dofadr[jid])
            self._initial_qpos7[color] = self.model.qpos0[qadr : qadr + 7].copy()

        self.reset()

    @property
    def default_instruction(self) -> str:
        return "把桌上的瓶子都扔进左边垃圾桶"

    @property
    def object_display_names(self) -> dict[str, str]:
        return {"red": "红盖水瓶", "green": "青柠饮料瓶", "yellow": "黄瓶", "blue": "蓝瓶"}

    @property
    def zone_display_names(self) -> dict[str, str]:
        return {"left_zone": "左侧垃圾桶", "right_tray": "桌面右侧", "center": "格子桌面"}

    @property
    def quick_instructions(self) -> list[dict[str, str]]:
        return [
            {"label": "全扔进垃圾桶", "text": "把桌上的瓶子都扔进左边垃圾桶"},
            {"label": "先扔红盖水瓶", "text": "先把红盖水瓶扔进左边垃圾桶"},
            {"label": "青柠瓶放右边", "text": "把青柠饮料瓶放到桌子右边"},
            {"label": "哦不对·换青柠瓶", "text": "哦不对，把青柠饮料瓶扔进左边垃圾桶"},
            {"label": "手里改放右边", "text": "等等别扔了，把手里的瓶子放到桌子右边"},
        ]

    @property
    def available_cameras(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for name, info in self._camera_presets.items():
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0:
                out.append({"name": name, "label": str(info["label"])})
        return out

    @property
    def camera_presets(self) -> dict[str, dict[str, object]]:
        return self._camera_presets

    def set_camera(self, camera_name: str) -> bool:
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cid < 0:
            if self.cam_id < 0:
                raise ValueError(f"Unknown camera: {camera_name}")
            return False
        self.camera_name = camera_name
        self.cam_id = cid
        preset = self._camera_presets.get(camera_name)
        self._mirror_view = bool(preset["mirror"]) if preset is not None else False
        self._ee_trail.clear()
        return True

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.config.viewport_height,
                width=self.config.viewport_width,
            )
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def home_ee_pos(self, side: ArmSide | None = None) -> np.ndarray:
        s = side or self.active_arm
        return R1LITE_LEFT_HOME_EE.copy() if s == "left" else R1LITE_RIGHT_HOME_EE.copy()

    def reset(self, block_positions: dict[BlockColor, tuple[float, float, float]] | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._hidden_colors.clear()
        self._ee_trail.clear()
        self.sim_time_s = 0.0
        self.active_arm = "left"

        for qidx, aidx, val in zip(self.torso_qadr, self.torso_act_ids, R1LITE_TORSO_HOME):
            self.data.qpos[qidx] = float(val)
            self.data.ctrl[aidx] = float(val)

        for side in ("left", "right"):
            q_home, _ = self.ik.solve(self.home_ee_pos(side), side=side, torso_q=R1LITE_TORSO_HOME)
            for qidx, aidx, val in zip(self.arm_qadr[side], self.arm_act_ids[side], q_home):
                self.data.qpos[qidx] = float(val)
                self.data.ctrl[aidx] = float(val)
            g1, g2 = self.grip_qadr[side]
            ag1, ag2 = self.grip_act_ids[side]
            self.data.qpos[g1] = self.gripper_open
            self.data.qpos[g2] = -self.gripper_open
            self.data.ctrl[ag1] = self.gripper_open
            self.data.ctrl[ag2] = -self.gripper_open

        if block_positions is not None:
            for color, pos in block_positions.items():
                if color in self.cube_qpos_adrs:
                    self._set_block_pose(color, np.asarray(pos, dtype=float))
        else:
            for color in self.active_colors:
                qadr = self.cube_qpos_adrs[color]
                vadr = self.cube_qvel_adrs[color]
                self.data.qpos[qadr : qadr + 7] = self._initial_qpos7[color]
                self.data.qvel[vadr : vadr + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)
        for _ in range(30):
            self._apply_gravity_comp()
            mujoco.mj_step(self.model, self.data)
        self.sim_time_s = 0.0

    def _apply_gravity_comp(self) -> None:
        for dof in self._robot_dof_ids:
            self.data.qfrc_applied[dof] = self.data.qfrc_bias[dof]

    def _set_block_pose(self, color: BlockColor, xyz: np.ndarray, keep_quat: bool = False) -> None:
        qadr = self.cube_qpos_adrs[color]
        vadr = self.cube_qvel_adrs[color]
        self.data.qpos[qadr : qadr + 3] = xyz
        if not keep_quat and color in self._initial_qpos7:
            self.data.qpos[qadr + 3 : qadr + 7] = self._initial_qpos7[color][3:7]
        self.data.qvel[vadr : vadr + 6] = 0.0

    def set_arm_targets(self, side: ArmSide, q6: np.ndarray, gripper: float) -> None:
        jmin = self.ik.arm_jnt_min[side]
        jmax = self.ik.arm_jnt_max[side]
        clipped = np.clip(q6, jmin, jmax)
        for aidx, val in zip(self.arm_act_ids[side], clipped):
            self.data.ctrl[aidx] = float(val)
        g = float(np.clip(gripper, 0.0, 0.048))
        ag1, ag2 = self.grip_act_ids[side]
        self.data.ctrl[ag1] = g
        self.data.ctrl[ag2] = -g

    def step_physics(self, dt_s: float) -> None:
        n_steps = max(1, int(round(dt_s / self.model.opt.timestep)))
        for _ in range(n_steps):
            self._apply_gravity_comp()
            mujoco.mj_step(self.model, self.data)
        self.sim_time_s += n_steps * float(self.model.opt.timestep)
        self._ee_trail.append(self.project_world_to_pixel(self.get_ee_pos()))

    def get_torso_q(self) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.torso_qadr], dtype=float)

    def get_arm_q6(self, side: ArmSide) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qadr[side]], dtype=float)

    def get_arm_gripper_opening(self, side: ArmSide) -> float:
        g1, g2 = self.grip_qadr[side]
        return float(0.5 * (abs(self.data.qpos[g1]) + abs(self.data.qpos[g2])))

    def get_gripper_opening(self) -> float:
        return self.get_arm_gripper_opening(self.active_arm)

    def get_arm_ee_pos(self, side: ArmSide) -> np.ndarray:
        return self.data.site_xpos[self.grasp_site_ids[side]].copy()

    def get_ee_pos(self) -> np.ndarray:
        return self.get_arm_ee_pos(self.active_arm)

    def get_block_pos(self, color: BlockColor) -> np.ndarray:
        return self.data.xpos[self.cube_body_ids[color]].copy()

    def can_arm_reach(self, side: ArmSide, xy: tuple[float, float] | np.ndarray) -> bool:
        x, y = float(xy[0]), float(xy[1])
        if not (0.39 <= x <= 0.62):
            return False
        if side == "left":
            return -0.04 <= y <= 0.62
        return -0.44 <= y <= 0.04

    def choose_arm_for_point(self, xy: tuple[float, float] | np.ndarray, prefer: ArmSide | None = None) -> ArmSide:
        y = float(xy[1])
        if prefer is not None and self.can_arm_reach(prefer, xy):
            return prefer
        return "left" if y >= 0.0 else "right"

    def is_block_visible(self, color: BlockColor) -> bool:
        if color not in self.cube_body_ids or color in self._hidden_colors:
            return False
        pos = self.get_block_pos(color)
        in_bin = float(np.hypot(pos[0] - LAB_TRASH_BIN_XY[0], pos[1] - LAB_TRASH_BIN_XY[1])) <= 0.15 and pos[2] >= 0.01
        on_table = 0.32 <= pos[0] <= 1.02 and -0.52 <= pos[1] <= 0.44 and pos[2] >= self.table_z - 0.06
        in_air = 0.30 <= pos[0] <= 0.90 and -0.55 <= pos[1] <= 0.72 and pos[2] >= 0.50
        return bool(in_bin or on_table or in_air)

    def classify_zone(self, xyz: np.ndarray) -> TargetZone:
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if float(np.hypot(x - LAB_TRASH_BIN_XY[0], y - LAB_TRASH_BIN_XY[1])) <= 0.145 and z <= 0.72:
            return TargetZone.LEFT_ZONE
        if y <= -0.18 and z >= self.table_z - 0.05:
            return TargetZone.RIGHT_TRAY
        return TargetZone.CENTER

    def detect_held_block_for_arm(self, side: ArmSide) -> BlockColor | None:
        """Real physical finger-pad contact sensor check (no oracle)."""
        ee = self.get_arm_ee_pos(side)
        opening = self.get_arm_gripper_opening(side)
        if opening > 0.039:
            return None

        pad1, pad2 = self.tip_pad_ids[side]
        hits1: set[int] = set()
        hits2: set[int] = set()
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == pad1:
                hits1.add(g2)
            elif g2 == pad1:
                hits1.add(g1)
            if g1 == pad2:
                hits2.add(g2)
            elif g2 == pad2:
                hits2.add(g1)

        for color in self.active_colors:
            if color in self._hidden_colors:
                continue
            gid = self.cube_geom_ids[color]
            pos = self.get_block_pos(color)
            dist = float(np.linalg.norm(pos - ee))
            if gid in hits1 and gid in hits2 and dist < 0.068:
                return color
            if (gid in hits1 or gid in hits2) and dist < 0.055 and opening > 0.015:
                return color
            if pos[2] > self.table_z + 0.055 and dist < 0.062 and opening < 0.039:
                return color
        return None

    def detect_held_block(self) -> BlockColor | None:
        held = self.detect_held_block_for_arm(self.active_arm)
        if held is not None:
            return held
        other: ArmSide = "left" if self.active_arm == "right" else "right"
        return self.detect_held_block_for_arm(other)

    def pick_drop_slot(self, zone: TargetZone, exclude_color: BlockColor | None = None) -> np.ndarray:
        if zone == TargetZone.LEFT_ZONE:
            return LAB_TRASH_DROP_SLOTS[0].copy()
        slots = LAB_RIGHT_TABLE_SLOTS if zone == TargetZone.RIGHT_TRAY else LAB_HANDOVER_SLOTS
        occupied: list[np.ndarray] = []
        for c in self.active_colors:
            if c == exclude_color or not self.is_block_visible(c):
                continue
            pos = self.get_block_pos(c)
            if self.classify_zone(pos) == TargetZone.LEFT_ZONE:
                continue
            occupied.append(pos[:2])
        best_slot = slots[0]
        best_score = -1.0
        for slot in slots:
            if not occupied:
                return slot.copy()
            clear = True
            min_norm = 9.9
            for occ in occupied:
                dx = abs(float(slot[0] - occ[0]))
                dy = abs(float(slot[1] - occ[1]))
                if dx < 0.085 and dy < 0.095:
                    clear = False
                min_norm = min(min_norm, float(np.hypot(dx / 0.085, dy / 0.095)))
            if clear:
                return slot.copy()
            if min_norm > best_score:
                best_score = min_norm
                best_slot = slot
        return best_slot.copy()

    def pick_handover_slot(self, exclude_color: BlockColor | None = None) -> np.ndarray:
        return self.pick_drop_slot(TargetZone.CENTER, exclude_color=exclude_color)

    def _find_collision_free_xy(self, desired_xy: tuple[float, float], exclude_color: BlockColor) -> tuple[float, float]:
        x_in, y_in = float(desired_xy[0]), float(desired_xy[1])
        if x_in < 0.39:
            x_in += 0.16
        base = np.array([x_in, y_in], dtype=float)
        others = [self.get_block_pos(c)[:2] for c in self.active_colors if c != exclude_color and self.is_block_visible(c)]
        x_lo, x_hi, y_lo, y_hi = 0.42, 0.59, -0.36, 0.34

        def _clear(xy: np.ndarray) -> bool:
            if not (x_lo <= xy[0] <= x_hi and y_lo <= xy[1] <= y_hi):
                return False
            return all(not (abs(float(xy[0] - o[0])) < 0.085 and abs(float(xy[1] - o[1])) < 0.095) for o in others)

        if _clear(base):
            return float(base[0]), float(base[1])
        for r in (0.05, 0.09, 0.13, 0.17):
            for deg in range(0, 360, 30):
                cand = base + np.array([r * np.cos(np.deg2rad(deg)), r * np.sin(np.deg2rad(deg))])
                if _clear(cand):
                    return float(cand[0]), float(cand[1])
        return float(np.clip(base[0], x_lo, x_hi)), float(np.clip(base[1], -0.10, 0.10))

    def displace_block(self, color: BlockColor, target_xy: tuple[float, float]) -> tuple[float, tuple[float, float]]:
        old_pos = self.get_block_pos(color).copy()
        old_px = self.project_world_to_pixel(old_pos)
        sx, sy = self._find_collision_free_xy(target_xy, exclude_color=color)
        new_pos = np.array([sx, sy, self.table_z + 0.026], dtype=float)
        self._hidden_colors.discard(color)
        self._set_block_pose(color, new_pos)
        mujoco.mj_forward(self.model, self.data)
        return float(np.linalg.norm(new_pos[:2] - old_pos[:2]) * 100.0), old_px

    def hide_block(self, color: BlockColor) -> tuple[float, float]:
        old_px = self.project_world_to_pixel(self.get_block_pos(color))
        self._hidden_colors.add(color)
        idx = self.active_colors.index(color) if color in self.active_colors else 0
        self._set_block_pose(color, R1LITE_HIDDEN_BLOCK_BASE + np.array([0.0, (idx - 0.5) * 0.15, 0.0]))
        mujoco.mj_forward(self.model, self.data)
        return old_px

    def restore_block(self, color: BlockColor, xy: tuple[float, float] = (0.52, 0.02)) -> None:
        self._hidden_colors.discard(color)
        sx, sy = self._find_collision_free_xy(xy, exclude_color=color)
        self._set_block_pose(color, np.array([sx, sy, self.table_z + 0.026], dtype=float))
        mujoco.mj_forward(self.model, self.data)

    def zone_label_world_positions(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            (0.47, 0.58, 0.62),
            (0.54, -0.32, self.table_z + 0.01),
        )

    def random_center_xy(self, rng: np.random.Generator) -> tuple[float, float]:
        return (float(rng.uniform(0.46, 0.57)), float(rng.uniform(-0.14, 0.16)))

    def project_world_to_pixel(self, world_xyz: Iterable[float], camera_name: str | None = None) -> tuple[float, float]:
        if camera_name is None:
            cid = self.cam_id
            mirror = self._mirror_view
        else:
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            preset = self._camera_presets.get(camera_name)
            mirror = bool(preset["mirror"]) if preset is not None else False
        pt = np.asarray(list(world_xyz), dtype=float)
        cam_pos = self.data.cam_xpos[cid]
        cam_mat = self.data.cam_xmat[cid].reshape(3, 3)
        rel = pt - cam_pos
        x_c = float(np.dot(rel, cam_mat[:, 0]))
        y_c = float(np.dot(rel, cam_mat[:, 1]))
        z_c = max(float(-np.dot(rel, cam_mat[:, 2])), 0.05)

        h = self.config.viewport_height
        w = self.config.viewport_width
        fovy_rad = float(np.deg2rad(self.model.cam_fovy[cid]))
        fy = 0.5 * h / np.tan(0.5 * fovy_rad)
        fx = fy

        u = 0.5 * w + fx * (x_c / z_c)
        v = 0.5 * h - fy * (y_c / z_c)
        if mirror:
            u = (w - 1) - u
        return float(u), float(v)

    def unproject_camera_pixel_to_table_xy(
        self,
        camera_name: str,
        u_px: float,
        v_px: float,
        plane_z: float | None = None,
    ) -> tuple[float, float]:
        """Exact pinhole ray-plane intersection from any MuJoCo camera pixel onto table plane."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        preset = self._camera_presets.get(camera_name)
        mirror = bool(preset["mirror"]) if preset is not None else False
        z_plane = (self.table_z + 0.026) if plane_z is None else float(plane_z)
        h = self.config.viewport_height
        w = self.config.viewport_width
        u_unflip = (w - 1) - u_px if mirror else u_px
        fovy_rad = float(np.deg2rad(self.model.cam_fovy[cid]))
        fy = 0.5 * h / np.tan(0.5 * fovy_rad)
        fx = fy
        ray_cam = np.array([(u_unflip - 0.5 * w) / fx, (0.5 * h - v_px) / fy, -1.0], dtype=float)
        cam_pos = self.data.cam_xpos[cid]
        cam_mat = self.data.cam_xmat[cid].reshape(3, 3)
        ray_world = cam_mat @ ray_cam
        if abs(float(ray_world[2])) < 1e-6:
            return 0.50, 0.0
        t = (z_plane - float(cam_pos[2])) / float(ray_world[2])
        hit = cam_pos + max(0.05, t) * ray_world
        return float(np.clip(hit[0], 0.41, 0.61)), float(np.clip(hit[1], -0.40, 0.40))

    def unproject_pixel_to_table_xy(self, u: float, v: float, plane_z: float | None = None) -> tuple[float, float]:
        return self.unproject_camera_pixel_to_table_xy(self.camera_name, u, v, plane_z=plane_z)

    def estimate_visual_grasp_yaw(self, camera_name: str, rgb: np.ndarray, u_px: float, v_px: float) -> float:
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        cam_mat = self.data.cam_xmat[cid].reshape(3, 3)
        return estimate_bottle_yaw_from_crop(rgb, u_px, v_px, cam_mat)

    def render_rgb_camera(self, camera_name: str) -> np.ndarray:
        """Render RGB frame from any named MuJoCo camera without changing user's viewer camera."""
        renderer = self._ensure_renderer()
        renderer.update_scene(self.data, camera=camera_name)
        rgb = renderer.render()
        preset = self._camera_presets.get(camera_name)
        if preset is not None and bool(preset["mirror"]):
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        return rgb

    def render_rgb(self) -> np.ndarray:
        return self.render_rgb_camera(self.camera_name)

    def _project_cube_bbox(self, center: np.ndarray) -> tuple[int, int, int, int]:
        h = 0.042
        us: list[float] = []
        vs: list[float] = []
        for dx in (-h, h):
            for dy in (-h, h):
                for dz in (-h * 0.7, h * 0.7):
                    u, v = self.project_world_to_pixel(center + np.array([dx, dy, dz]))
                    us.append(u)
                    vs.append(v)
        return (int(round(min(us))), int(round(min(vs))), int(round(max(us))), int(round(max(vs))))

    def capture_snapshot(self, render: bool = True) -> SceneSnapshot:
        rgb = (
            self.render_rgb()
            if render
            else np.zeros((self.config.viewport_height, self.config.viewport_width, 3), dtype=np.uint8)
        )
        positions: dict[BlockColor, tuple[float, float, float]] = {}
        zones: dict[BlockColor, TargetZone] = {}
        visible: dict[BlockColor, bool] = {}
        bboxes: dict[BlockColor, tuple[int, int, int, int]] = {}
        for color in self.active_colors:
            pos = self.get_block_pos(color)
            positions[color] = (float(pos[0]), float(pos[1]), float(pos[2]))
            zones[color] = self.classify_zone(pos)
            visible[color] = self.is_block_visible(color)
            bboxes[color] = self._project_cube_bbox(pos)
        ee = self.get_ee_pos()
        lz_w, rz_w = self.zone_label_world_positions()
        return SceneSnapshot(
            sim_time_s=self.sim_time_s,
            rgb_frame=rgb,
            block_positions=positions,
            block_zones=zones,
            block_visible=visible,
            block_bboxes_px=bboxes,
            ee_pos=(float(ee[0]), float(ee[1]), float(ee[2])),
            ee_trail_px=list(self._ee_trail),
            gripper_opening=self.get_gripper_opening(),
            held_color=self.detect_held_block(),
            zone_labels_px={
                "left_zone": self.project_world_to_pixel(lz_w),
                "right_tray": self.project_world_to_pixel(rz_w),
            },
        )

    def all_blocks_in_zone(self, zone: TargetZone) -> bool:
        return all(
            self.is_block_visible(c) and self.classify_zone(self.get_block_pos(c)) == zone
            for c in self.active_colors
        )
