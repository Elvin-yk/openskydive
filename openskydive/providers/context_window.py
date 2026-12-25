"""Zero-LLM context window budgeting, recent-frame retention, and hysteresis compaction."""

from __future__ import annotations

from typing import Any

IMAGE_TOKEN_ESTIMATE = 1200


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Roughly estimate prompt tokens for Chat Completions messages without a tokenizer."""
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total += max(1, len(content) // 4)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image_url":
                    total += IMAGE_TOKEN_ESTIMATE
                elif ptype == "text":
                    total += max(1, len(str(part.get("text") or "")) // 4)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    total += max(1, len(str(fn.get("arguments") or "")) // 4)
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            total += max(1, len(reasoning) // 4)
        total += 4
    return total


def _has_image(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)


def prune_old_images(messages: list[dict[str, Any]], *, keep_recent_frames: int = 2) -> list[dict[str, Any]]:
    """Keep image blocks on the latest *keep_recent_frames* user messages and strip older ones."""
    keep = max(0, int(keep_recent_frames))
    image_indices = [i for i, m in enumerate(messages) if _has_image(m)]
    if len(image_indices) <= keep:
        return list(messages)
    keep_set = set(image_indices[-keep:]) if keep > 0 else set()
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx in image_indices and idx not in keep_set:
            content = msg.get("content")
            if isinstance(content, list):
                text_only = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
                out.append({**msg, "content": text_only})
                continue
        out.append(msg)
    return out


def _turn_chunks(body: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into complete turn units starting at each user message."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in body:
        if msg.get("role") == "user" and current:
            chunks.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        chunks.append(current)
    return chunks


def _summarize_chunks(chunks: list[list[dict[str, Any]]]) -> str:
    lines: list[str] = []
    for chunk in chunks:
        for msg in chunk:
            role = msg.get("role")
            if role == "tool":
                text = " ".join(str(msg.get("content") or "").split())
                if text:
                    lines.append(f"- {text[:160]}")
            elif role == "assistant" and msg.get("content"):
                text = " ".join(str(msg.get("content") or "").split())
                if text:
                    lines.append(f"- assistant: {text[:120]}")
    if not lines:
        return "[Compacted earlier turns]"
    body = "\n".join(lines[-12:])
    return f"[Compacted earlier turns]\n{body}"


def compact_hysteresis(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 48000,
    high_ratio: float = 0.90,
    low_ratio: float = 0.50,
    keep_recent_frames: int = 2,
    max_messages: int | None = None,
) -> list[dict[str, Any]]:
    """Keep history strictly append-only below limits; compact oldest turn chunks above them."""
    if len(messages) <= 2:
        return list(messages)
    high_limit = int(max(1, max_tokens) * high_ratio)
    low_limit = int(max(1, max_tokens) * low_ratio)
    over_tokens = estimate_messages_tokens(messages) >= high_limit
    over_count = max_messages is not None and len(messages) > max_messages
    if not over_tokens and not over_count:
        return list(messages)

    system = messages[0]
    working = prune_old_images(messages[1:], keep_recent_frames=keep_recent_frames)
    candidate = [system, *working]
    tokens_ok = not over_tokens or estimate_messages_tokens(candidate) <= low_limit
    count_ok = max_messages is None or len(candidate) <= max_messages
    if tokens_ok and count_ok:
        return candidate

    chunks = _turn_chunks(working)
    if len(chunks) <= 1:
        return candidate

    folded: list[list[dict[str, Any]]] = []
    while len(chunks) > 1:
        folded.append(chunks.pop(0))
        summary_msg = {"role": "user", "content": _summarize_chunks(folded)}
        remaining = [m for ch in chunks for m in ch]
        candidate = [system, summary_msg, *remaining]
        tokens_ok = not over_tokens or estimate_messages_tokens(candidate) <= low_limit
        count_ok = max_messages is None or len(candidate) <= max_messages
        if tokens_ok and count_ok:
            break
    return candidate
