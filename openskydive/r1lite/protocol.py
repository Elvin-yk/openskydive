"""Protocol types, pure-vision grounding metadata, and white-box HybridCache telemetry for R1 Lite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Literal


class BlockColor(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"

    @property
    def zh_short(self) -> str:
        return {
            BlockColor.RED: "红瓶",
            BlockColor.YELLOW: "黄",
            BlockColor.GREEN: "青柠瓶",
            BlockColor.BLUE: "蓝",
        }[self]

    @property
    def zh_name(self) -> str:
        return {
            BlockColor.RED: "红盖水瓶",
            BlockColor.YELLOW: "黄瓶",
            BlockColor.GREEN: "青柠饮料瓶",
            BlockColor.BLUE: "蓝瓶",
        }[self]

    @property
    def visual_description(self) -> str:
        return {
            BlockColor.RED: "the red-capped clear plastic water bottle on the white table",
            BlockColor.GREEN: "the green lime beverage bottle on the white table",
            BlockColor.YELLOW: "the yellow block on the white table",
            BlockColor.BLUE: "the blue block on the white table",
        }[self]

    @classmethod
    def parse(cls, raw: str) -> "BlockColor | None":
        key = raw.strip().lower()
        mapping = {
            "red": cls.RED,
            "红": cls.RED,
            "红块": cls.RED,
            "红色": cls.RED,
            "红盖": cls.RED,
            "红盖瓶": cls.RED,
            "红盖水瓶": cls.RED,
            "水瓶": cls.RED,
            "矿泉水": cls.RED,
            "矿泉水瓶": cls.RED,
            "农夫山泉": cls.RED,
            "water": cls.RED,
            "water_bottle": cls.RED,
            "red_bottle": cls.RED,
            "yellow": cls.YELLOW,
            "黄": cls.YELLOW,
            "green": cls.GREEN,
            "绿": cls.GREEN,
            "绿块": cls.GREEN,
            "绿色": cls.GREEN,
            "青柠": cls.GREEN,
            "青柠瓶": cls.GREEN,
            "小青柠": cls.GREEN,
            "青柠饮料瓶": cls.GREEN,
            "柠檬": cls.GREEN,
            "柠檬瓶": cls.GREEN,
            "饮料": cls.GREEN,
            "饮料瓶": cls.GREEN,
            "绿瓶": cls.GREEN,
            "lime": cls.GREEN,
            "lime_bottle": cls.GREEN,
            "green_bottle": cls.GREEN,
            "blue": cls.BLUE,
            "蓝": cls.BLUE,
        }
        return mapping.get(key)


class TargetZone(str, Enum):
    LEFT_ZONE = "left_zone"
    RIGHT_TRAY = "right_tray"
    CENTER = "center"

    @property
    def zh_name(self) -> str:
        return {
            TargetZone.LEFT_ZONE: "左侧垃圾桶",
            TargetZone.RIGHT_TRAY: "桌面右侧",
            TargetZone.CENTER: "格子桌面",
        }[self]

    @classmethod
    def parse(cls, raw: str) -> "TargetZone | None":
        key = raw.strip().lower()
        mapping = {
            "left": cls.LEFT_ZONE,
            "left_zone": cls.LEFT_ZONE,
            "left_area": cls.LEFT_ZONE,
            "trash": cls.LEFT_ZONE,
            "trash_bin": cls.LEFT_ZONE,
            "bin": cls.LEFT_ZONE,
            "左区": cls.LEFT_ZONE,
            "左侧": cls.LEFT_ZONE,
            "垃圾桶": cls.LEFT_ZONE,
            "左边垃圾桶": cls.LEFT_ZONE,
            "左侧垃圾桶": cls.LEFT_ZONE,
            "right": cls.RIGHT_TRAY,
            "right_tray": cls.RIGHT_TRAY,
            "right_table": cls.RIGHT_TRAY,
            "table_right": cls.RIGHT_TRAY,
            "tray": cls.RIGHT_TRAY,
            "右盘": cls.RIGHT_TRAY,
            "右侧": cls.RIGHT_TRAY,
            "右边": cls.RIGHT_TRAY,
            "右侧托盘": cls.RIGHT_TRAY,
            "右侧桌面": cls.RIGHT_TRAY,
            "桌面右侧": cls.RIGHT_TRAY,
            "桌子右边": cls.RIGHT_TRAY,
            "托盘": cls.RIGHT_TRAY,
            "center": cls.CENTER,
            "table": cls.CENTER,
            "桌面": cls.CENTER,
        }
        return mapping.get(key)


class TriggerReason(str, Enum):
    INITIAL = "初始规划"
    INSTRUCTION_CHANGE = "语音/改指令"
    BARGE_IN = "语音打断回滚"
    TARGET_MOVED = "外部移物"
    TARGET_DISAPPEARED = "目标消失"
    TARGET_REAPPEARED = "重新出现"
    RETRACT_PREFETCH = "回撤预取"
    REPLAN = "视觉重规划"


class ArmPhase(str, Enum):
    IDLE = "待命"
    WAITING = "等待"
    APPROACH = "接近"
    DESCEND = "下降"
    GRASP = "夹取"
    LIFT = "提起"
    CARRY = "搬运"
    PLACE = "下放"
    RELEASE = "松爪"
    RETRACT = "回撤"
    ROUND_DONE = "本轮结束"
    ALL_IN_TRAY = "任务完成"


class RequestStatus(str, Enum):
    WAITING = "等待中"
    STREAMING = "推理中"
    COMPLETED = "已完成"
    CANCELLED = "已回滚撤销"
    INTERRUPTED = "被打断"


@dataclass(frozen=True)
class ActionCommand:
    """Single compact action line plus optional pure-vision 2D->3D grounding target."""

    kind: Literal["pick_place", "redirect", "finish", "wait"]
    color: BlockColor | None = None
    zone: TargetZone | None = None
    visual_target_xy: tuple[float, float] | None = None
    visual_grasp_yaw: float | None = None
    visual_pixel_norm1000: tuple[int, int] | None = None
    vision_err_cm: float | None = None
    ground_ms: float = 0.0
    inspect_triggered: bool = False
    coord_min_prob: float | None = None

    def format_short(self) -> str:
        if self.kind == "pick_place" and self.color and self.zone:
            return f"{self.color.zh_short} → {self.zone.zh_name}"
        if self.kind == "redirect" and self.zone:
            return f"空中改向 → {self.zone.zh_name}"
        if self.kind == "finish":
            return "清理完成"
        return "等待观察"

    def to_dsl(self) -> str:
        if self.kind == "pick_place" and self.color and self.zone:
            return f"PICK_PLACE {self.color.value} {self.zone.value}"
        if self.kind == "redirect" and self.zone:
            return f"REDIRECT {self.zone.value}"
        if self.kind == "finish":
            return "FINISH"
        return "WAIT"


_PICK_RE = re.compile(r"PICK_PLACE\s+([A-Za-z_\u4e00-\u9fff]+)\s+([A-Za-z_\u4e00-\u9fff]+)", re.I)
_REDIR_RE = re.compile(r"REDIRECT\s+([A-Za-z_\u4e00-\u9fff]+)", re.I)


def parse_action_line(raw: str) -> ActionCommand | None:
    """Parse one compact command line emitted by Qwen3.5 white-box HybridCache."""
    text = (raw or "").strip().strip("`\"'")
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    m = _PICK_RE.search(first_line)
    if m:
        col = BlockColor.parse(m.group(1))
        zone = TargetZone.parse(m.group(2))
        if col is not None and zone is not None:
            return ActionCommand(kind="pick_place", color=col, zone=zone)
    m2 = _REDIR_RE.search(first_line)
    if m2:
        zone = TargetZone.parse(m2.group(1))
        if zone is not None:
            return ActionCommand(kind="redirect", zone=zone)
    upper = first_line.upper()
    if upper.startswith("FINISH") or upper.startswith("DONE"):
        return ActionCommand(kind="finish")
    if upper.startswith("WAIT") or upper.startswith("<SILENT>"):
        return ActionCommand(kind="wait")
    return None


@dataclass
class HybridTelemetrySnapshot:
    """Live white-box Qwen3.5 HybridCache telemetry surfaced in Web HUD and API."""

    model_name: str = "Qwen3.5-4B (白盒 HybridCache)"
    pure_vision: bool = True
    linear_layers: int = 24
    full_layers: int = 8
    triton_fla_enabled: bool = False
    deltanet_mem_mb: float = 0.0
    full_attn_kv_mb: float = 0.0
    deltanet_state_norm: float = 0.0
    seq_len: int = 0
    frame_count: int = 0
    visual_tokens: int = 0
    last_vit_ms: float = 0.0
    last_prefill_ms: float = 0.0
    last_decode_ms: float = 0.0
    last_ground_ms: float = 0.0
    last_total_ms: float = 0.0
    rollback_count: int = 0
    last_rollback_ms: float = 0.0
    swa_compact_count: int = 0
    inspect_triggered: bool = False
    coord_min_prob: float | None = None
    visual_pixel_top_norm1000: tuple[int, int] | None = None
    visual_target_xy: tuple[float, float] | None = None
    vision_err_cm: float | None = None
    last_action_dsl: str = "WAIT"

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "pure_vision": self.pure_vision,
            "linear_layers": self.linear_layers,
            "full_layers": self.full_layers,
            "triton_fla_enabled": self.triton_fla_enabled,
            "deltanet_mem_mb": round(self.deltanet_mem_mb, 2),
            "full_attn_kv_mb": round(self.full_attn_kv_mb, 2),
            "deltanet_state_norm": round(self.deltanet_state_norm, 2),
            "seq_len": self.seq_len,
            "frame_count": self.frame_count,
            "visual_tokens": self.visual_tokens,
            "last_vit_ms": round(self.last_vit_ms, 1),
            "last_prefill_ms": round(self.last_prefill_ms, 1),
            "last_decode_ms": round(self.last_decode_ms, 1),
            "last_ground_ms": round(self.last_ground_ms, 1),
            "last_total_ms": round(self.last_total_ms, 1),
            "rollback_count": self.rollback_count,
            "last_rollback_ms": round(self.last_rollback_ms, 3),
            "swa_compact_count": self.swa_compact_count,
            "inspect_triggered": self.inspect_triggered,
            "coord_min_prob": self.coord_min_prob,
            "visual_pixel_top_norm1000": list(self.visual_pixel_top_norm1000) if self.visual_pixel_top_norm1000 else None,
            "visual_target_xy": [round(self.visual_target_xy[0], 4), round(self.visual_target_xy[1], 4)] if self.visual_target_xy else None,
            "vision_err_cm": round(self.vision_err_cm, 2) if self.vision_err_cm is not None else None,
            "last_action_dsl": self.last_action_dsl,
        }


@dataclass
class RequestRecord:
    req_id: int
    epoch: int
    trigger: TriggerReason
    start_time_s: float
    status: RequestStatus = RequestStatus.WAITING
    decide_ms: float | None = None
    ground_ms: float | None = None
    total_ms: float | None = None
    end_time_s: float | None = None
    first_tool_time_s: float | None = None
    commands: list[ActionCommand] = field(default_factory=list)
    raw_text: str = ""
    has_external_trigger_marker: bool = False
    rolled_back: bool = False
    inspect_triggered: bool = False
    vision_err_cm: float | None = None

    @property
    def summary_label(self) -> str:
        if self.commands:
            return self.commands[0].format_short()
        return self.trigger.value


@dataclass
class TimelineArmSpan:
    phase: ArmPhase
    start_s: float
    end_s: float | None = None


@dataclass
class ToastMessage:
    text: str
    position: Literal["top_left", "top_center", "top_right"]
    tone: Literal["info", "warn", "success"]
    created_s: float
    duration_s: float = 2.6


@dataclass
class SceneSnapshot:
    sim_time_s: float
    rgb_frame: object
    block_positions: dict[BlockColor, tuple[float, float, float]]
    block_zones: dict[BlockColor, TargetZone]
    block_visible: dict[BlockColor, bool]
    block_bboxes_px: dict[BlockColor, tuple[int, int, int, int]]
    ee_pos: tuple[float, float, float]
    ee_trail_px: list[tuple[float, float]]
    gripper_opening: float
    held_color: BlockColor | None
    zone_labels_px: dict[str, tuple[float, float]]


@dataclass
class HudState:
    sim_time_s: float
    model_name: str
    instruction: str
    instruction_changed_active: bool
    arm_phase: ArmPhase
    active_task_color: BlockColor | None
    active_task_zone: TargetZone | None
    pending_count: int
    missed_grasp_count: int
    release_count: int
    instruction_change_count: int
    external_move_count: int
    cancelled_plan_count: int
    active_request: RequestRecord | None
    recent_requests: list[RequestRecord]
    planner_spans: list[RequestRecord]
    arm_spans: list[TimelineArmSpan]
    toasts: list[ToastMessage]
    target_color_overlay: BlockColor | None
    target_disturbance_origin_px: tuple[float, float] | None
    vision_crosshair_px: tuple[float, float] | None
    hybrid_telemetry: HybridTelemetrySnapshot
    snapshot: SceneSnapshot
