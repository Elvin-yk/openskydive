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

from vllm_fixture import completion, engine
from time_limits import HANG_S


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


@pytest.mark.parametrize("profile,preroll", [("step", False), ("continuous", False), ("continuous", True)])
@pytest.mark.parametrize("x,outcome", [(800, "correct"), (200, "wrong"), (500, "miss")])
def test_controller_and_verifier_are_independent(profile, preroll, x, outcome):
    async def scenario():
        warmed = asyncio.Event()
        answers = iter(("Click: blue button", f'{{"x": {x}, "y": 500}}', "Done"))

        async def respond(payload):
            # Continuous prefetch may arrive before or during the first turn.
            # A one-token preparation does not consume a foreground reply.
            if payload["max_tokens"] == 1:
                warmed.set()
                return completion("", reason="length")
            return completion(next(answers))

        async with engine(respond=respond) as (adapter, calls):
            registry = AdapterRegistry()
            registry.register(adapter)
            app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"),
                                     auth_tokens={"local"})
            async with TestServer(app) as server:
                async with client(str(server.make_url("/")), "local", profile) as c:
                    if preroll:
                        await c.engine.open_media(listening=False)
                        await asyncio.wait_for(warmed.wait(), HANG_S)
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
