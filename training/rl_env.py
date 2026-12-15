"""Verifiable desktop RL environment for OpenSkydive post-training.

The environment wraps the deterministic 1280x800 virtual desktop as a
Gym-style reset/step loop with **programmatic, verifiable rewards**:

* ``reset`` starts a fresh virtual desktop and optionally opens a random
  unrelated app for layout/state diversity;
* ``step`` validates and executes one OpenSkydive ``Action`` and returns
  ``(observation, reward, done, info)``;
* rewards combine verifiable task success (+1.0), partial progress shaping,
  action-validity penalties and a small per-step cost;
* tasks are generated deterministically from a seed across notes, messages,
  file deletion, opening apps, photo annotation and GitHub starring.

The exported task JSONL and rollouts are consumed by ``collect_rollouts.py``,
``train_grpo.py`` and reward-weighted SFT/RL post-training stages.

Example::

    python training/rl_env.py --export training/data/rl_tasks.jsonl --n 64 --seed 7
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import Action, ActionError, normalize_action  # noqa: E402
from openskydive.backends.base import ActionResult  # noqa: E402
from openskydive.backends.virtual import APPS, APP_TITLES, INITIAL_FILES, VirtualDesktop, VirtualRuntime  # noqa: E402

TASK_CATEGORIES = ("notes", "message", "delete", "open_app", "annotate", "star")

NOTE_TEXTS = [
    "Buy milk and call the design team on Friday.",
    "The launch checklist is ready for review.",
    "Ship the weekly update before noon tomorrow.",
    "Remember to review the safety monitor thresholds.",
    "Book a room for the sprint review at 2 pm.",
    "OpenSkydive runs real-time computer-use tasks locally.",
    "Meet the team at nine thirty in the morning.",
    "Send the revised roadmap to the team.",
    "Draft the release notes for version zero point two.",
    "Follow up with the customer about the invoice.",
    "下周二上午十点开会讨论新版本。",
    "实时响应和随时打断是最重要的体验。",
    "把用户反馈整理成三条改进建议。",
    "今天的发布清单已经准备好了。",
]
MESSAGE_TEXTS = [
    "The launch checklist is ready",
    "Running the final checks now",
    "The demo went great — thanks everyone!",
    "The new onboarding video is uploaded.",
    "Please send me the latest roadmap.",
    "The benchmark finished with five out of five.",
    "Let's ship the beta on Friday afternoon.",
    "发布清单已经准备好了",
    "演示很顺利，谢谢大家",
    "请把最新的路线图发给我",
]
FILE_NAMES = list(INITIAL_FILES)


@dataclass
class EnvTask:
    task_id: str
    instruction: str
    category: str
    verifier: str
    params: dict[str, Any] = field(default_factory=dict)
    max_steps: int = 8
    initial_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task": self.instruction,
            "instruction": self.instruction,
            "category": self.category,
            "verifier": self.verifier,
            "params": self.params,
            "max_steps": self.max_steps,
            "initial_state": self.initial_state,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "EnvTask":
        return EnvTask(
            task_id=str(data.get("task_id") or data.get("id") or ""),
            instruction=str(data.get("instruction") or data.get("task") or ""),
            category=str(data.get("category") or "notes"),
            verifier=str(data.get("verifier") or data.get("category") or "notes"),
            params=dict(data.get("params") or {}),
            max_steps=int(data.get("max_steps", 8)),
            initial_state=dict(data.get("initial_state") or {}),
        )


def _rng_for(seed: int, index: int, salt: str = "") -> random.Random:
    return random.Random(f"{seed}:{index}:{salt}")


def generate_tasks(n: int = 64, seed: int = 0, *, max_steps: int = 8, start_index: int = 0) -> list[EnvTask]:
    """Generate a deterministic, application-diverse task suite."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if n < 0 or start_index < 0:
        raise ValueError("task count and start_index must be non-negative")
    tasks: list[EnvTask] = []
    for i in range(start_index, start_index + int(n)):
        rng = _rng_for(seed, i, "task")
        category = TASK_CATEGORIES[i % len(TASK_CATEGORIES)]
        task_id = f"rl_{seed}_{i:04d}_{category}"
        initial: dict[str, Any] = {}
        if category == "notes":
            text = rng.choice(NOTE_TEXTS)
            # Add a unique short suffix so answers cannot be memorized across epochs.
            if rng.random() < 0.7:
                text = f"{text} ({seed}-{i})"
            template = rng.choice(
                [
                    "Write a note: {x}",
                    "Take a note: {x}",
                    "Save this in Notes: {x}",
                    "Create a note that says: {x}",
                    "在笔记里写下：{x}",
                    "帮我记一条笔记：{x}",
                ]
            )
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction=template.format(x=text),
                    category=category,
                    verifier="notes_exact",
                    params={"text": text},
                    max_steps=max_steps,
                    initial_state=initial,
                )
            )
        elif category == "message":
            text = rng.choice(MESSAGE_TEXTS)
            if rng.random() < 0.7:
                text = f"{text} [{seed}-{i}]"
            template = rng.choice(
                [
                    "Send a message: {x}",
                    "Message Skydive Team: {x}",
                    "Send a message to Skydive Team: {x}",
                    "给 Skydive Team 发消息：{x}",
                ]
            )
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction=template.format(x=text),
                    category=category,
                    verifier="message_exact",
                    params={"text": text},
                    max_steps=max_steps,
                )
            )
        elif category == "delete":
            fname = rng.choice(FILE_NAMES)
            template = rng.choice(["Delete {x}", "Remove {x} permanently", "删除 {x}"])
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction=template.format(x=fname),
                    category=category,
                    verifier="file_deleted",
                    params={"file": fname},
                    max_steps=max_steps,
                )
            )
        elif category == "open_app":
            app = rng.choice(APPS)
            other = rng.choice([a for a in APPS if a != app])
            initial["active_app"] = other if rng.random() < 0.5 else None
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction=f"Open {APP_TITLES[app]}",
                    category=category,
                    verifier="app_open",
                    params={"app": app},
                    max_steps=max_steps,
                    initial_state=initial,
                )
            )
        elif category == "annotate":
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction="Circle the sun in the photo",
                    category=category,
                    verifier="photo_circle_sun",
                    params={},
                    max_steps=max_steps,
                )
            )
        else:  # star
            tasks.append(
                EnvTask(
                    task_id=task_id,
                    instruction="Star wr-web/openskydive on GitHub",
                    category=category,
                    verifier="repo_starred",
                    params={},
                    max_steps=max_steps,
                )
            )
    return tasks


def load_tasks(path: Path | None, *, n_tasks: int, seed: int, max_steps: int) -> list[EnvTask]:
    """Use generated tasks only when no task file was requested."""
    if path is None:
        return generate_tasks(n_tasks, seed, max_steps=max_steps)
    tasks = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                task = EnvTask.from_dict(row)
                if not task.task_id.strip() or not task.instruction.strip() or task.max_steps < 1:
                    raise ValueError("expected task ID, instruction and positive max_steps")
                if task.task_id in seen:
                    raise ValueError(f"duplicate task ID {task.task_id}")
                seen.add(task.task_id)
                tasks.append(task)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not tasks:
        raise ValueError(f"no tasks in {path}")
    return tasks


def verify_desktop(task: EnvTask, desktop: VirtualDesktop) -> tuple[bool, float, str]:
    """Return ``(success, progress_0_to_1, detail)`` from the desktop state."""
    params = task.params
    if task.verifier in {"notes_exact", "message_exact"} and not str(params.get("text") or "").strip():
        return False, 0.0, "missing target text"
    if task.verifier == "notes_exact":
        target = str(params.get("text") or "")
        actual = desktop.notes_text or ""
        if actual.strip() == target.strip():
            return True, 1.0, "note text matches task exactly"
        common = 0
        limit = min(len(actual), len(target))
        while common < limit and actual[common] == target[common]:
            common += 1
        if desktop.active_app == "notes":
            progress = min(0.95, 0.1 + 0.85 * (common / max(1, len(target)))) if target else 0.1
        else:
            progress = min(0.05, common / max(1, len(target))) if target else 0.0
        return False, progress, f"note text mismatch ({len(actual)}/{len(target)} chars)"
    if task.verifier == "message_exact":
        target = str(params.get("text") or "")
        if desktop.messages == [target]:
            return True, 1.0, "message sent to Skydive Team"
        if desktop.messages:
            return False, 0.0, "unexpected or additional messages sent"
        actual = desktop.draft or ""
        common = 0
        limit = min(len(actual), len(target))
        while common < limit and actual[common] == target[common]:
            common += 1
        if desktop.active_app == "messages":
            progress = min(0.85, 0.1 + 0.75 * (common / max(1, len(target)))) if target else 0.1
        else:
            progress = min(0.05, 0.75 * (common / max(1, len(target)))) if target else 0.0
        return False, progress, "message not sent yet"
    if task.verifier == "file_deleted":
        fname = str(params.get("file") or "")
        if fname not in INITIAL_FILES:
            return False, 0.0, "target was absent from the initial desktop"
        if any(other not in desktop.files for other in INITIAL_FILES if other != fname):
            return False, 0.0, "a different file was deleted"
        if fname not in desktop.files:
            return True, 1.0, f"{fname} deleted"
        progress = 0.5 if desktop.selected_file == fname else (0.15 if desktop.active_app == "files" else 0.0)
        return False, progress, f"{fname} still present"
    if task.verifier == "app_open":
        app = str(params.get("app") or "")
        if desktop.active_app == app:
            return True, 1.0, f"{APP_TITLES.get(app, app)} is open"
        return False, 0.0, f"active app is {desktop.active_app!r}"
    if task.verifier == "photo_circle_sun":
        sun = desktop.layout_targets().get("photos:sun")
        if desktop.active_app == "photos" and sun:
            sx, sy = sun
            for ann in desktop.annotations:
                if ann.get("shape") in {"circle", "highlight"} and ann.get("x") is not None and ann.get("y") is not None:
                    dist = ((float(ann["x"]) - sx) ** 2 + (float(ann["y"]) - sy) ** 2) ** 0.5
                    if dist <= 140.0:
                        return True, 1.0, f"circle annotation near sun (dist={dist:.0f}px)"
            if desktop.annotations:
                return False, 0.5, "annotation exists but is not a circle near the sun"
            return False, 0.25, "photo is open; no annotation yet"
        return False, 0.1 if desktop.active_app == "photos" else 0.0, "photo not annotated"
    if task.verifier == "repo_starred":
        if desktop.starred:
            return True, 1.0, "wr-web/openskydive starred"
        return False, 0.3 if desktop.active_app == "browser" else 0.0, "repo not starred"
    return False, 0.0, f"unknown verifier {task.verifier!r}"


class VerifiableDesktopEnv:
    """Async reset/step environment with verifiable task rewards."""

    def __init__(self, *, max_steps: int | None = None, step_cost: float = 0.01, invalid_penalty: float = 0.1) -> None:
        self.max_steps = int(max_steps) if max_steps is not None else None
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.step_cost = float(step_cost)
        self.invalid_penalty = float(invalid_penalty)
        self.runtime = VirtualRuntime()
        self.task: EnvTask | None = None
        self.steps = 0
        self.done = False
        self.last_progress = 0.0
        self.history: list[dict[str, Any]] = []
        self._prev_action_sig: str | None = None

    @property
    def desktop(self) -> VirtualDesktop:
        return self.runtime.desktop

    @property
    def screen_size(self) -> tuple[int, int]:
        return self.runtime.size

    def _capture_sync(self) -> Image.Image:
        # VirtualDesktop.render is synchronous and deterministic; bypass the async
        # lock only inside our own reset (no concurrent execute is in flight).
        return self.desktop.render()

    async def reset(self, task: EnvTask | dict[str, Any] | None = None, *, seed: int = 0, task_index: int = 0) -> dict[str, Any]:
        if task is None:
            task = generate_tasks(1, seed=seed, max_steps=self.max_steps or 8, start_index=task_index)[0]
        elif isinstance(task, dict):
            task = EnvTask.from_dict(task)
        if task.max_steps < 1:
            raise ValueError("task max_steps must be positive")
        if self.max_steps is not None and task.max_steps > self.max_steps:
            task = replace(task, max_steps=self.max_steps)
        self.task = task
        self.runtime = VirtualRuntime()
        active_app = task.initial_state.get("active_app")
        if active_app in APPS:
            self.runtime.desktop.open_app(active_app)
        self.steps = 0
        self.done = False
        self.last_progress = 0.0
        self.history = []
        self._prev_action_sig = None
        success, progress, detail = verify_desktop(task, self.desktop)
        if success:
            raise ValueError(f"task {task.task_id} already solved at reset")
        self.last_progress = progress
        image = self._capture_sync()
        return {
            "task": task.instruction,
            "task_id": task.task_id,
            "category": task.category,
            "screen": image,
            "screen_size": self.screen_size,
            "metadata": self._metadata(success, progress, detail),
            "history": [],
        }

    def _metadata(self, success: bool = False, progress: float = 0.0, detail: str = "") -> dict[str, Any]:
        meta = dict(self.desktop.metadata())
        meta["mode"] = "virtual"
        # Include only actionable state, matching runtime metadata layout.
        if "targets" in meta:
            meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
        meta["env"] = {
            "steps": self.steps,
            "max_steps": self.task.max_steps if self.task else self.max_steps,
            "done": self.done,
            "success": success,
            "progress": round(float(progress), 4),
            "verifier": self.task.verifier if self.task else None,
        }
        if detail:
            meta["env"]["detail"] = detail
        return meta

    async def capture(self) -> Image.Image:
        return await self.runtime.capture()

    async def step(self, action: Action | dict[str, Any] | str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.task is None:
            raise RuntimeError("reset() must be called before step()")
        if self.done:
            image = await self.capture()
            success, progress, detail = verify_desktop(self.task, self.desktop)
            return (
                {
                    "task": self.task.instruction,
                    "task_id": self.task.task_id,
                    "category": self.task.category,
                    "screen": image,
                    "screen_size": self.screen_size,
                    "metadata": self._metadata(success, progress, detail),
                    "history": list(self.history),
                },
                0.0,
                True,
                {"success": success, "progress": progress, "detail": "episode already done", "error": "already_done"},
            )
        self.steps += 1
        action_error: str | None = None
        act: Action | None = None
        try:
            data = action.to_dict() if isinstance(action, Action) else action
            if isinstance(data, str):
                data = json.loads(data)
            raw = data["action"] if isinstance(data, dict) and isinstance(data.get("action"), dict) else data
            act = normalize_action(raw, *self.screen_size)
        except (ActionError, TypeError, ValueError, OverflowError) as exc:
            action_error = str(exc)

        if act is None:
            self.history.append({"step": self.steps, "action": None, "ok": False, "detail": f"invalid action: {action_error}"})
            reward = -self.invalid_penalty - self.step_cost
            success, progress, detail = verify_desktop(self.task, self.desktop)
            self.done = self.steps >= self.task.max_steps
            image = await self.capture()
            obs = {
                "task": self.task.instruction,
                "task_id": self.task.task_id,
                "category": self.task.category,
                "screen": image,
                "screen_size": self.screen_size,
                "metadata": self._metadata(success, progress, detail),
                "history": list(self.history),
            }
            return obs, reward, self.done, {
                "success": False,
                "progress": progress,
                "detail": detail,
                "error": action_error,
                "termination": "max_steps" if self.done else None,
                "action_result": {"ok": False, "detail": f"invalid action: {action_error}"},
            }

        sig = json.dumps(act.to_dict(), sort_keys=True, ensure_ascii=False)
        repeated = sig == self._prev_action_sig
        self._prev_action_sig = sig
        terminal = act.type in {"ask", "done"}
        if terminal:
            result = ActionResult(False, f"{act.type} before task completion")
        else:
            result = await self.runtime.execute(act, cursor_speed=0, annotate_ttl_ms=60000)
        self.history.append(
            {
                "step": self.steps,
                "action": act.to_dict(),
                "describe": act.describe(),
                "ok": result.ok,
                "detail": result.detail,
            }
        )
        success, progress, detail = verify_desktop(self.task, self.desktop)
        gain = max(0.0, progress - self.last_progress)
        self.last_progress = max(self.last_progress, progress)
        reward = 0.25 * gain - self.step_cost
        if not result.ok:
            reward -= self.invalid_penalty
        if repeated:
            reward -= 0.02
        if success:
            reward += 1.0
            self.done = True
        if terminal or self.steps >= self.task.max_steps:
            self.done = True
        info = {
            "success": success,
            "progress": round(progress, 4),
            "detail": detail,
            "action_result": {"ok": result.ok, "detail": result.detail},
            "repeated_action": repeated,
        }
        if self.done and not success:
            info["termination"] = act.type if terminal else "max_steps"
        image = await self.capture()
        obs = {
            "task": self.task.instruction,
            "task_id": self.task.task_id,
            "category": self.task.category,
            "screen": image,
            "screen_size": self.screen_size,
            "metadata": self._metadata(success, progress, detail),
            "history": list(self.history),
        }
        return obs, round(float(reward), 6), self.done, info


def export_tasks(path: Path, n: int = 64, seed: int = 0, max_steps: int = 8) -> dict[str, Any]:
    tasks = generate_tasks(n, seed, max_steps=max_steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in tasks) + ("\n" if tasks else ""),
        encoding="utf-8",
    )
    return {
        "path": str(path),
        "tasks": len(tasks),
        "seed": seed,
        "categories": {c: sum(1 for t in tasks if t.category == c) for c in TASK_CATEGORIES},
    }


def _verify_scripted_episodes(seed: int = 0, tasks: int = 6, *, max_steps: int = 8) -> dict[str, Any]:
    """Run the scripted virtual-desktop expert through the env for smoke/CI."""

    async def scenario():
        env = VerifiableDesktopEnv()
        picked = generate_tasks(tasks, seed=seed, max_steps=max_steps)
        from openskydive.providers.base import PlanContext
        from openskydive.providers.mock import MockProvider

        planner = MockProvider()
        rows = []
        for task in picked:
            obs = await env.reset(task)
            total = 0.0
            info: dict[str, Any] = {}
            while not env.done:
                history = list(env.history)
                ctx = PlanContext(
                    task=task.instruction,
                    step=env.steps + 1,
                    screen=obs["screen"],
                    screen_size=env.screen_size,
                    history=history,
                    metadata=obs["metadata"],
                )
                plan = planner._plan(ctx)
                action = plan.get("action")
                obs, reward, done, info = await env.step(action)
                total += reward
                if done:
                    break
            rows.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "steps": env.steps,
                    "success": bool(info.get("success")),
                    "reward": round(total, 4),
                    "detail": info.get("detail"),
                }
            )
        return rows

    return {"episodes": asyncio.run(scenario())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", default="", help="Write generated tasks JSONL to this path")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Run scripted expert smoke episodes")
    parser.add_argument("--out", default="", help="Optional JSON output for smoke results")
    args = parser.parse_args(argv)
    if args.export:
        meta = export_tasks(Path(args.export), args.n, args.seed, args.max_steps)
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    if args.smoke:
        result = _verify_scripted_episodes(args.seed, max_steps=args.max_steps)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        if not all(episode["success"] for episode in result["episodes"]):
            return 1
    if not args.export and not args.smoke:
        print(json.dumps({"tasks": len(generate_tasks(args.n, args.seed, max_steps=args.max_steps))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
