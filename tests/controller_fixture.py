"""Exercise Direct and Step with scripted proposals and in-memory desktop state."""

import json
from contextlib import AsyncExitStack, asynccontextmanager
from unittest.mock import AsyncMock, Mock

from aiohttp.test_utils import TestServer

from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.providers.base import Provider
from openskydive.store import Store
from openskydive.ui_elements import Control, ControlSnapshot


class Script(Provider):
    def __init__(self, *replies):
        super().__init__()
        self.replies = replies
        self.requests = []

    async def stream_raw(self, ctx):
        self.requests.append(ctx)
        yield json.dumps({"actions": self.replies[len(self.requests) - 1]})


DONE = {"type": "done", "text": "Reported by model"}
CLICK = {"type": "click", "x": 93, "y": 103, "label": "Notes"}


@asynccontextmanager
async def desktop(transport, provider, *, clarification_planner=None, **settings):
    async with AsyncExitStack() as stack:
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
                       monitor="off", grounding_anchor=False, ui_settle=False, **settings)
        if transport == "gateway":
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(route="test-only", provider_factory=lambda: provider))
            gw = create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))
            http = await stack.enter_async_context(TestServer(gw))
            cfg.update({"gateway_url": str(http.make_url("/")), "gateway_profile": "step"})
        rt = VirtualRuntime()
        rt.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=provider if transport == "direct" else None,
                             clarification_planner=clarification_planner)
        try:
            yield engine, rt
        finally:
            await engine.close()
            store.close()
            rt.close()


def assisted(engine, runtime, *, native=False):
    engine.settings.grounding_anchor = True
    engine.settings.windows_uia_actions = native
    runtime.mode = "real"
    runtime.metadata = lambda: {"mode": "real", "active_window": "Fixture"}
    controls = runtime.controls = WindowsControls(Mock(return_value=(123, 12)), Mock(return_value=123))
    item = Control((123, 45), "Button", "Notes", (80, 90, 152, 124), True, "Invoke")
    controls.observe = AsyncMock(return_value=ControlSnapshot((123, 12), runtime.size, (item,)))
    controls.verify = AsyncMock(return_value=True)
    controls.activate = AsyncMock(return_value=ActionResult(True, "UIA Invoke dispatched. Effect unverified."))
    return controls
