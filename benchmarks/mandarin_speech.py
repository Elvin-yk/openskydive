"""Replay synthetic Mandarin speech offline for local Whisper. No desktop or microphone."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import struct
import unicodedata
from importlib.metadata import version
from pathlib import Path

from openskydive.gateway.stt import GatewaySTT

from .continuous_smoke import load_pcm
from .hud_onset import PHRASES, RATE, controls, load_phrase
from .run_info import revision
from .voice_replay import wav_bytes
from .windows_apps.speech import _interpret

COMMANDS = {
    "insert": (
        "在记事本里写入明早动身。",
        "请在记事本中输入风筝。",
        "在记事本里面输入西南方向。",
        "在记事本中输入，带上雨具。",
        "在记事本里键入星光。",
        "麻烦在记事本当前文档中输入好久不见。",
    ),
    "append": (
        "在记事本当前文档末尾追加到站。",
        "请在记事本活动文档的结尾添加完毕。",
        "在记事本当前文档的末尾写入六点关门。",
    ),
    "replace": (
        "把记事本当前文档的全部文字替换为重新排队。",
        "将记事本活动文档的所有内容替换成新的开始。",
        "请把记事本当前文档所有文字替换成晚安。",
    ),
    "other": (
        "在计算器里输入三十五。",
        "在计时器中输入十秒。",
        "在笔记本里输入书名。",
        "在记账本里输入总额。",
        "在备忘录里输入出发时间。",
        "在便笺里输入导航地址。",
        "请在浏览器中输入杭州。",
        "在画图里输入红色标题。",
        "请在写字板中输入山谷。",
        "在计算器当前文档末尾追加数字。",
        "把纪念册当前文档的所有文字替换成晚安。",
        "将笔记本当前文档的全部内容替换为天气真好。",
    ),
    "negative": (
        "现在几点？",
        "请停止。",
        "取消。",
        "只看一下，不要输入。",
        "记事本怎么换行？",
        "把记事本关掉。",
        "计算器里是空的。",
        "鼠标移到浏览器这里，不要点。",
        "不要替换记事本里的内容。",
        "这是一本笔记本。",
        "计时开始。",
        "别输入了。",
    ),
}
# Independent references include punctuation. Never infer expected text from the parser.
VALUES = {
    "insert": ("明早动身。", "风筝。", "西南方向。", "带上雨具。", "星光。", "好久不见。"),
    "append": ("到站。", "完毕。", "六点关门。"),
    "replace": ("重新排队。", "新的开始。", "晚安。"),
}
SHORT = {key: value for key, value in PHRASES.items() if key.startswith("zh-")}


def inventory() -> list[tuple[str, str, int]]:
    """Public SAPI inputs and speaking rates. Short prompts match the onset inventory."""
    return [
        (f"{group}-{i}", phrase, i % 3 - 1)
        for group, phrases in COMMANDS.items() for i, phrase in enumerate(phrases)
    ] + [(key, phrase, 0) for key, phrase in SHORT.items()]


def nonspeech() -> dict[str, bytes]:
    """Include the seven-second silence that produced a command with Whisper base."""
    rng = random.Random(99)
    return {
        **{key: pcm + bytes(2 * RATE) for key, pcm in controls().items()},
        "long-silence": bytes(2 * RATE * 7),
        "hum": struct.pack("<32000h", *(int(1100 * math.sin(i * math.pi / 160)) for i in range(32000))),
        "room": struct.pack("<64000h", *(rng.randint(-55, 55) for _ in range(64000))),
        "noise": struct.pack("<32000h", *(rng.randint(-2500, 2500) for _ in range(32000))),
        "clicks": (bytes(10230) + struct.pack("<h", 30000) * 5) * 7,
    }


def stimuli(directory: Path) -> dict[str, bytes]:
    """Check all source files before loading the model. Include realistic endpoint padding."""
    clips = {}
    for key, _, _ in inventory():
        path = directory / (key + ".wav")
        if key in SHORT:
            clips[key] = load_phrase(path)
            clips["padded-" + key] = bytes(11200) + clips[key] + bytes(28800)
        else:
            clips[key] = load_pcm(path, clip=False)
    return {**clips, **nonspeech()}


def _short_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().rstrip(".。!！,，?？").strip()


def score(key: str, text: str) -> dict:
    """Inspect the verb, target and literal only after recognition has returned."""
    origin = key.removeprefix("padded-")
    group, _, index = key.partition("-")
    result = {"nonempty": bool(text.strip())}
    intent, (operation, target), value = _interpret(text)
    if group in VALUES:
        bound = (operation, target) == (group, "notepad")
        result.update(group="edit", bound=bound, review=bound and intent == "review",
                      exact=bound and value == VALUES[group][int(index)],
                      wrong_operation=target == "notepad" and operation != group)
    else:
        result["unexpected_editor"] = target == "notepad"
        if origin in SHORT:
            result.update(group="short" if key == origin else "padded",
                          agreement=_short_text(text) == SHORT[origin])
        else:
            result["group"] = group if group in COMMANDS else "nonspeech"
    return result


def summarize(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        group = groups.setdefault(row["group"], {"count": 0})
        group["count"] += 1
        for field, value in row.items():
            if isinstance(value, bool):
                group[field] = group.get(field, 0) + int(value)
    return groups


async def evaluate(engine: GatewaySTT, clips: dict[str, bytes]) -> list[dict]:
    """Use the production local adapter. Never send references, retry, or repair transcripts."""
    if engine.mode != "local":
        raise ValueError("Local file recognition required")
    rows = []
    for key, pcm in clips.items():
        result = await engine.transcribe(wav_bytes(pcm), language="zh")
        if not result["ok"]:
            raise RuntimeError(f"Local transcription failed for {key}")
        rows.append({
            "case": key, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            "samples": len(pcm) // 2, "recognition_ms": result["latency_ms"],
            **score(key, result["text"]),
        })
    return rows


def cached_model(model: str) -> Path:
    from faster_whisper.utils import download_model

    # Require a tokenizer too. A partial snapshot must not trigger a tokenizers Hub request.
    path = Path(download_model(model, local_files_only=True))
    if not all((path / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json")):
        raise ValueError("Incomplete model snapshot")
    return path


def _model_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with (path / "model.bin").open("rb") as weights:
        while block := weights.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech-dir", type=Path, required=True, help="Synthetic -Mandarin WAV files")
    parser.add_argument("--model", choices=("base", "small"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    os.environ["HF_HUB_OFFLINE"] = "1"
    clips = stimuli(args.speech_dir)
    try:
        path = cached_model(args.model)
        engine = GatewaySTT(backend="whisper", model=str(path), device="cpu", compute_type="int8")
        if engine.mode != "local" or not engine.preload():
            raise RuntimeError
    except Exception:
        parser.error("Install faster-whisper and cache the selected model and tokenizer first")
    report = {
        **revision(), "level": "E1", "os": [platform.system(), platform.version()],
        "python": platform.python_version(), "engine": version("faster-whisper"),
        "ctranslate2": version("ctranslate2"), "model_sha256": _model_fingerprint(path),
        "model": args.model, "device": "cpu", "compute": "int8", "language": "zh",
        "sample_rate": RATE, "microphone": False, "desktop": False,
    }
    rows = asyncio.run(evaluate(engine, clips))
    report.update(summary=summarize(rows), trials=rows)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
