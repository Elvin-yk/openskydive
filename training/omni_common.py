"""Shared prompt/data helpers for omni-model distillation and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = """You are OpenSkydive, a real-time computer-use agent controlling a desktop.
You see the current desktop screenshot (and sometimes the previous screenshot for temporal context). You may also receive the user's instruction as a spoken audio clip instead of text.
Reply with exactly ONE JSON object and nothing else:
{"thought": "<short reasoning>", "message": "<optional user update>", "action": {...}}
Optional batched form when the next two steps are deterministic:
{"thought": "<short reasoning>", "message": "", "actions": [{...}, {...}]}

Action objects (pixel coordinates, origin top-left):
- {"type":"click","x":int,"y":int,"label":"<what you click>"}
- {"type":"double_click","x":int,"y":int,"label":"..."}
- {"type":"right_click","x":int,"y":int,"label":"..."}
- {"type":"move","x":int,"y":int}
- {"type":"drag","x":int,"y":int,"to_x":int,"to_y":int}
- {"type":"scroll","x":int,"y":int,"amount":int}
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+s"}
- {"type":"wait","duration_ms":int}
- {"type":"annotate","shape":"circle|arrow|rect|highlight|text","x":int,"y":int,"to_x":int,"to_y":int,"text":"..."}
- {"type":"ask","text":"..."}
- {"type":"done","text":"..."}

Rules:
- Reply with ONE JSON object per step (or the optional batched form when asked).
- Always include a descriptive label on clicks.
- Use screen pixel coordinates matching the screenshot's resolution (stated in the user message).
- Reply with JSON only — no markdown fences, no extra text."""


def screen_size_of(record: dict[str, Any]) -> tuple[int, int]:
    size = record.get("screen_size") or [1280, 800]
    try:
        return int(size[0]), int(size[1])
    except Exception:  # noqa: BLE001
        return 1280, 800


def user_text(record: dict[str, Any], *, task: str | None = None, history: list[str] | None = None) -> str:
    task_text = record["task"] if task is None else task
    hist = record.get("history", []) if history is None else history
    sw, sh = screen_size_of(record)
    lines: list[str] = []
    if record.get("prev_image"):
        lines.append("You see two screenshots in order: the previous observation, then the current observation.")
    if record.get("audio"):
        lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
    else:
        lines.append(f"Task: {task_text}")
    lines.append(f"Screen size: {sw}x{sh} pixels.")
    if hist:
        lines.append("Previous steps:")
        lines.extend(f"- {h}" for h in hist[-10:])
    if record.get("target_kind") == "chunk":
        lines.append("The next two actions are deterministic. Reply with the batched form {\"thought\":...,\"actions\":[action1,action2]}.")
    else:
        lines.append("What is the next action? Reply with the JSON object only.")
    return "\n".join(lines)


def build_messages(
    record: dict[str, Any],
    dataset_dir: str | Path,
    *,
    include_target: bool = True,
    task: str | None = None,
    history: list[str] | None = None,
    include_audio: bool | None = None,
) -> list[dict[str, Any]]:
    data_dir = Path(dataset_dir)
    content: list[dict[str, Any]] = []
    if record.get("prev_image"):
        content.append({"type": "image", "image": str((data_dir / record["prev_image"]).resolve())})
    image_path = str((data_dir / record["image"]).resolve())
    content.append({"type": "image", "image": image_path})
    use_audio = bool(record.get("audio")) if include_audio is None else bool(include_audio)
    if use_audio:
        audio_path = str((data_dir / record["audio"]).resolve())
        content.append({"type": "audio", "audio": audio_path})
    content.append({"type": "text", "text": user_text(record, task=task, history=history)})
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    if include_target:
        target_text = json.dumps(record["target"], ensure_ascii=False, separators=(",", ":"))
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
    return messages


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
