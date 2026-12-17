"""Unit tests for OpenSkydive White-Box Qwen3.5 HybridCache × Galaxea R1 Lite module."""

from __future__ import annotations

import asyncio
import math
import struct
import json
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from openskydive.r1lite.protocol import (
    ActionCommand,
    ArmPhase,
    BlockColor,
    HybridTelemetrySnapshot,
    TargetZone,
    parse_action_line,
)
from openskydive.r1lite.voice_bridge import (
    R1LiteVoiceEngine,
    is_barge_in_partial,
    is_stop_command,
    normalize_voice_text,
)


def test_parse_action_line_variants() -> None:
    c1 = parse_action_line("PICK_PLACE red left_zone")
    assert c1 is not None and c1.kind == "pick_place"
    assert c1.color == BlockColor.RED and c1.zone == TargetZone.LEFT_ZONE

    c2 = parse_action_line("`PICK_PLACE green right_tray`\nignored extra line")
    assert c2 is not None and c2.kind == "pick_place"
    assert c2.color == BlockColor.GREEN and c2.zone == TargetZone.RIGHT_TRAY

    c3 = parse_action_line("REDIRECT right_tray")
    assert c3 is not None and c3.kind == "redirect" and c3.zone == TargetZone.RIGHT_TRAY

    c4 = parse_action_line("FINISH")
    assert c4 is not None and c4.kind == "finish"

    c5 = parse_action_line("WAIT")
    assert c5 is not None and c5.kind == "wait"

    assert parse_action_line("nonsense output") is None


def test_voice_normalization_and_bargein() -> None:
    assert normalize_voice_text("  嗯  ") == ""
    assert normalize_voice_text("，把青柠瓶放右边。") == "把青柠瓶放右边"

    assert is_stop_command("停下")
    assert is_stop_command("先别动！")
    assert is_stop_command("哦不对")
    assert not is_stop_command("把红盖水瓶扔进左边垃圾桶")

    assert is_barge_in_partial("哦不对把青柠瓶放右边")
    assert is_barge_in_partial("停一下")
    assert is_barge_in_partial("stop right now")
    assert not is_barge_in_partial("把桌上的瓶子都扔进左边垃圾桶")


def test_estimate_bottle_yaw_from_crop_horizontal_and_angled() -> None:
    pytest.importorskip("mujoco")
    from openskydive.r1lite.env import estimate_bottle_yaw_from_crop

    # Synthetic overhead camera looking down -Z with cam_right = +X, cam_up = +Y (-dv -> +Y)
    cam_xmat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )

    # White background with a green elongated bottle lying at +30 deg in world XY (so dv = -tan(30)*du)
    h, w = 200, 200
    rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    angle = math.radians(30.0)
    cx, cy = 100.0, 100.0
    for t in np.linspace(-30.0, 30.0, 120):
        for s in np.linspace(-5.0, 5.0, 20):
            u = int(round(cx + t * math.cos(angle) - s * math.sin(angle)))
            v = int(round(cy - t * math.sin(angle) - s * math.cos(angle)))
            if 0 <= u < w and 0 <= v < h:
                rgb[v, u] = (40, 175, 60)

    est_yaw = estimate_bottle_yaw_from_crop(rgb, cx, cy, cam_xmat, crop_half_px=56)
    diff = abs(est_yaw - angle)
    diff = min(diff, abs(diff - math.pi))
    assert math.degrees(diff) < 8.0, f"Expected ~30 deg, got {math.degrees(est_yaw):.1f} deg"


def test_r1lite_env_ik_and_web_server_subpath_and_rollback() -> None:
    pytest.importorskip("mujoco")
    from openskydive.r1lite.env import R1LiteSimConfig, R1LiteTabletopEnv
    from openskydive.r1lite.orchestrator import QwenR1LiteOrchestrator
    from openskydive.r1lite.qwen_planner import MockQwenR1LitePlanner
    from openskydive.r1lite.web_server import INDEX_HTML, R1LiteWebRuntime, create_r1lite_app

    assert "const API_BASE = location.pathname" in INDEX_HTML
    assert "apiUrl('/api/voice/status')" in INDEX_HTML
    assert "wsUrl('/ws/voice')" in INDEX_HTML

    env = R1LiteTabletopEnv(R1LiteSimConfig())
    # Stub render_rgb_camera for headless environments without EGL/OSMesa
    dummy_rgb = np.full((env.config.viewport_height, env.config.viewport_width, 3), 180, dtype=np.uint8)
    env.render_rgb = lambda: dummy_rgb  # type: ignore[method-assign]
    env.render_rgb_camera = lambda _cam: dummy_rgb  # type: ignore[method-assign]

    # Verify pinhole unprojection round-trip accuracy on top_cam (< 0.1 cm)
    gt_red = env.get_block_pos(BlockColor.RED)
    u, v = env.project_world_to_pixel(gt_red, camera_name="top_cam")
    unproj = env.unproject_camera_pixel_to_table_xy("top_cam", u, v, plane_z=float(gt_red[2]))
    assert math.hypot(unproj[0] - float(gt_red[0]), unproj[1] - float(gt_red[1])) < 1e-3

    planner = MockQwenR1LitePlanner(latency_ms=10.0)
    orch = QwenR1LiteOrchestrator(env, planner)
    voice = R1LiteVoiceEngine.__new__(R1LiteVoiceEngine)
    voice.language = "zh"
    voice.active_silence_ms = 480
    voice._factory = None
    voice.available = False
    voice.backend_name = "test_stub"
    voice.reason = "stub"

    async def _run_http() -> None:
        runtime = R1LiteWebRuntime(env, orch, voice, web_fps=15.0, auto_start=False)
        app = create_r1lite_app(runtime)
        async with TestClient(TestServer(app)) as client:
            r_idx = await client.get("/")
            assert r_idx.status == 200
            html = await r_idx.text()
            assert "OpenSkydive · 千问白盒 HybridCache" in html

            r_health = await client.get("/health")
            assert r_health.status == 200
            h_data = await r_health.json()
            assert h_data["ok"] is True
            assert h_data["hybrid"]["pure_vision"] is True

            r_sync = await client.get("/api/sync?after=0&max=2")
            assert r_sync.status == 200
            blob = await r_sync.read()
            cnt = struct.unpack_from("<I", blob, 0)[0]
            assert cnt >= 1

            r_ins = await client.post("/api/instruction", json={"text": "把桌上的瓶子都扔进左边垃圾桶"})
            assert r_ins.status == 200
            await asyncio.sleep(0.08)

            r_pause = await client.post("/api/pause", json={"reason": "单元测试急停"})
            assert r_pause.status == 200
            p_data = await r_pause.json()
            assert p_data["ok"] is True
            assert p_data["rollback_count"] >= 1

            r_cam = await client.post("/api/camera", json={"camera": "top_cam"})
            assert r_cam.status == 200
            assert (await r_cam.json())["camera"] == "top_cam"

            r_rst = await client.post("/api/reset", json={})
            assert r_rst.status == 200

    asyncio.run(_run_http())
