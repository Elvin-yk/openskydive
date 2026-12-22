"""Test scoring against real sockets and scripted proposals, never a live desktop."""

import asyncio

import pytest
from aiohttp.test_utils import TestServer

from benchmarks.continuous_smoke import scene
from benchmarks.load_panel import Panel, client
from openskydive.actions import Action
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.stt import GatewaySTT

from vllm_fixture import engine


def test_button_receipt_cannot_replace_a_visible_effect():
    async def scenario():
        panel = Panel()
        panel.start(scene(0))
        assert (await panel.execute(Action("click", x=39, y=11))).ok
        result = panel.check("blue")
        assert result["dispatches"] == result["extra_inputs"] == 1
        assert not result["matched"] and result["effect_ms"] is None
        assert (await panel.execute(Action("click", x=690, y=290))).ok
        result = panel.check("blue")
        assert result["matched"] and result["dispatches"] == 2
        assert result["extra_inputs"] == result["incorrect_inputs"] == 1
        assert not panel.check("red")["matched"]
        panel.frame = scene(0)
        assert not panel.check("blue")["matched"]

    asyncio.run(scenario())


@pytest.mark.parametrize("profile", ["step", "continuous"])
@pytest.mark.parametrize("x,outcome", [(800, "correct"), (200, "wrong"), (500, "miss")])
def test_controller_and_verifier_are_independent(profile, x, outcome):
    async def scenario():
        async with engine("Click: blue button", f'{{"x": {x}, "y": 500}}', "Done") as (adapter, calls):
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"),
                                     auth_tokens={"local"})
            async with TestServer(app) as server:
                async with client(str(server.make_url("/")), "local", profile) as c:
                    result = await c.run("blue", False)
                    assert c.session_id and calls
            assert result["dispatches"] == 1, result
            assert result["observation_ms"] <= result["proposal_ms"] <= result["dispatch_ms"]
            assert result["passed"] == result["matched"] == (outcome == "correct")
            assert result["false_done"] == (result["status"] == "done" and outcome != "correct")
            if outcome == "correct":
                assert result["dispatch_ms"] <= result["effect_ms"] <= result["elapsed_ms"]
            else:
                assert result["effect_ms"] is None and result["incorrect_inputs"] == 1

    asyncio.run(scenario())
