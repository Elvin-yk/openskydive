"""Explicit in-process clarification interface. No action or arbitrary reply text."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass
from typing import Awaitable, Callable

from .scope import TaskScope


QUESTIONS = {
    "target": "Which visible item do you mean? Include its exact name in a new instruction.",
    "state": "What should change? Give the item name and desired state in a new instruction.",
    "scope": "What single result do you want? Give one new instruction.",
}


@dataclass(frozen=True)
class Escalation:
    """One disposable reference to an observation, without content or persistent identifiers."""

    reference: str
    revision: int
    observation: int
    remaining_steps: int
    goal: str

    @classmethod
    def create(cls, revision: int, observation: int, remaining_steps: int, scope: TaskScope) -> Escalation:
        goal = ("locate" if scope.read_only else "select" if scope.selection_only else
                "control" if scope.control_goal else "entry" if scope.literal else "other")
        return cls(secrets.token_hex(16), revision, observation, remaining_steps, goal)

    def accept(self, reply: object) -> str | None:
        if (type(reply) is not Clarification or type(reply.reference) is not str
                or reply.reference != self.reference or type(reply.question) is not str):
            return None
        if reply.question == "state" and self.goal in {"locate", "select", "entry"}:
            return None
        return reply.question if reply.question in QUESTIONS else None


@dataclass(frozen=True)
class Clarification:
    reference: str
    question: str


ClarificationPlanner = Callable[[Escalation], Awaitable[Clarification]]

TIMEOUT_S = 1.0


class Consultation:
    """Hold at most one pending clarification, including its cancellation cleanup."""

    def __init__(self, planner: ClarificationPlanner):
        self.planner = planner
        self.pending: asyncio.Task | None = None

    def _finished(self, task: asyncio.Task) -> None:
        if self.pending is task:
            self.pending = None
        if not task.cancelled():
            task.exception()  # Discard a late failure without logging a provider payload.

    async def choose(self, request: Escalation, current: Callable[[], bool]) -> str | None:
        if self.pending is not None or request.remaining_steps <= 0:
            return None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + TIMEOUT_S

        async def submit():
            if current() and loop.time() < deadline:
                return await self.planner(request)

        task = self.pending = asyncio.create_task(submit(), name="openskydive-clarification")
        task.add_done_callback(self._finished)
        try:
            while current():
                remaining = deadline - loop.time()
                if remaining <= 0 or task.cancelled():
                    break
                if task.done():
                    return request.accept(task.result())
                await asyncio.wait({task}, timeout=min(remaining, .025))
        except Exception:
            # A failed planner or an unavailable window can only suppress advice.
            return None
        finally:
            if not task.done():
                task.cancel()
        return None
