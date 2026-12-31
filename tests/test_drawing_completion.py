"""Exercise terminal overlay groups without capturing or operating a desktop."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import Provider
from openskydive.store import Store

from time_limits import HANG_S


MARK = {"type": "annotate", "shape": "circle", "x": 350, "y": 300, "radius": 48, "fill": "#cc3300"}
PEN = {"type": "ink", "tool": "pen", "points": [[300, 380], [540, 400]], "width": 6}
DONE = {"type": "done", "text": "Finished"}


class GroupProvider(Provider):
    def __init__(self, actions):
        super().__init__()
        self.calls = 0
        self.actions = actions

    async def stream_raw(self, ctx):
        self.calls += 1
        yield json.dumps({"actions": self.actions if self.calls == 1 else [DONE]})


@pytest.mark.parametrize("case", [
    "success", "no_scene", "standalone_no_scene", "error", "cleared", "replaced", "stopped",
    "display_changed", "window_changed",
])
def test_terminal_request_requires_live_receipts_and_a_fresh_observation(case):
    async def run():
        separate = case == "standalone_no_scene"
        model = GroupProvider([MARK, PEN] if separate else [MARK, PEN, DONE])
        runtime, store = VirtualRuntime(), Store(":memory:")
        settings = Settings(monitor="off", takeover_guard=False, ui_settle=False, local_fast_commands=False,
                            vision_only=True, step_delay_ms=0, max_steps=3)
        engine = AgentEngine(settings, runtime, store, provider=model)
        execute = runtime.execute

        async def dispatch(action, **kwargs):
            if separate:
                return ActionResult(ok=True)
            if action.type == "ink" and case in {"no_scene", "error"}:
                return ActionResult(ok=case == "no_scene")
            return await execute(action, **kwargs)

        async def capture():
            if runtime.execute.await_count == 2:
                if case == "cleared":
                    runtime.clear_annotations()
                elif case == "replaced":
                    runtime.clear_annotations()
                    for call in runtime.execute.await_args_list:
                        await execute(call.args[0])
                elif case == "window_changed":
                    engine._foreground_id = lambda: 22
                elif case == "stopped":
                    engine._cancel.set()
                elif case == "display_changed":
                    return Image.new("RGB", (800, 600))
            return Image.new("RGB", runtime.size)

        engine._foreground_id = lambda: 11
        runtime.execute = AsyncMock(side_effect=dispatch)
        runtime.capture = AsyncMock(side_effect=capture)
        try:
            # A free sketch is screen-bound; control marks are pinned to the foreground window.
            task = "请圈出Notes和Files图标" if case == "window_changed" else "Draw two marks"
            result = await asyncio.wait_for(engine.run_task(task), HANG_S)
            assert model.calls == (2 if separate else 1)
            assert [a.args[0].type for a in runtime.execute.await_args_list] == ["annotate", "ink"]
            accepted = [e for e in result["events"] if e["type"] == "done"]
            if case == "success":
                assert result["status"] == "done" and len(accepted) == 1
                assert runtime.capture.await_count == 2
                assert len(runtime.overlay_snapshot()["items"]) == 2
                assert any(e["type"] == "drawing_checked" for e in result["events"])
            else:
                assert result["status"] != "done" and not accepted
                if case == "window_changed":
                    error, = [e["data"] for e in result["events"] if e["type"] == "error"]
                    assert (error.get("code"), error.get("cause")) == ("control_changed", "foreground_changed")
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())
