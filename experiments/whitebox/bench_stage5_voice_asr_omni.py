#!/usr/bin/env python3
"""Stage 5: Full-Duplex Voice Benchmarks on node-02 (Native Streaming ASR vs Native Audio-Tower Qwen2.5-Omni).

Evaluates all 6 edited, tempo-varied (0.85x / 1.0x / 1.15x / 1.3x / 1.4x), and zero-pause spliced
user voice scenarios across THREE genuine native pipelines:
  1. openskydive Native Streaming SenseVoice-Small int8 + Silero VAD (CPU, 0 MiB VRAM)
  2. openskydive Native Streaming Paraformer ZH-EN int8 + Silero VAD (CPU, 0 MiB VRAM)
  3. Native End-to-End Audio-Vision Qwen2.5-Omni-3B (GPU 1, raw 16kHz waveform -> Thinker, ZERO ASR!)
Plus evaluates White-Box Qwen3.5-4B Append-Only HybridCache decision accuracy directly on the noisy
ASR transcripts (including zero-pause single-breath self-correction '打开哔哩哔哩，哦不对，打开小红书').
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import time
from typing import Any
import wave

import numpy as np
from PIL import Image, ImageDraw
import torch

from openskydive.gateway.qwen_hybrid_kv import QwenHybridKVEngine
from openskydive.gateway.stt import GatewaySTT


BARGEIN_KEYWORDS = ("不对", "哦不对", "停", "别动", "等等", "等一下", "取消", "算了", "stop", "cancel")


def _is_bargein_text(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    return len(t) <= 10 and any(kw in t for kw in BARGEIN_KEYWORDS)


def _read_pcm16_wav(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        return wf.readframes(wf.getnframes())


def _canonical_intent_from_cmd(raw_cmd: str) -> str:
    clean = (raw_cmd or "").strip().lstrip("-•*0123456789. ").strip()
    u = clean.upper()
    if u.startswith("OPEN_URL"):
        low = clean.lower()
        if "bilibili" in low:
            return "open_bilibili"
        if "xiaohongshu" in low or "xhs" in low:
            return "open_xhs"
        return "open_url_other"
    if u.startswith("OPEN_BROWSER"):
        return "open_browser"
    if u.startswith("CLOSE_TABS") or u.startswith("CLOSE_ALL_TABS"):
        return "close_all_tabs"
    if u.startswith("CLOSE_BROWSER"):
        return "close_browser"
    if u.startswith("WAIT"):
        return "barge_in"
    if u.startswith("DONE"):
        return "done"
    return "unknown"


def run_streaming_asr_benchmark(dataset_dir: Path, manifest: dict, backend: str) -> dict[str, Any]:
    """Stream every edited scenario WAV in 32ms (1024-byte) PCM16 chunks through openskydive's native ASR."""
    stt = GatewaySTT(backend=backend)
    assert stt.supports_streaming, f"Backend {backend} does not support streaming: {stt.mode}"
    stt.preload()

    chunk_bytes = 512 * 2  # 32 ms @ 16 kHz PCM16LE (Silero VAD native frame)
    scenario_reports: list[dict[str, Any]] = []

    for sc in manifest["scenarios"]:
        wav_path = dataset_dir / sc["wav_rel"]
        pcm = _read_pcm16_wav(wav_path)
        sess = stt.create_stream_session()
        setter = getattr(sess, "set_agent_active", None)
        if callable(setter):
            setter(True)  # active full-duplex mode for fast barge-in

        # Drive SenseVoiceVadSession using exact virtual audio sample clock (32 ms/frame)
        # so offline replay matches real-time microphone VAD endpointing 1:1!
        audio_cursor_s = 0.0
        if hasattr(sess, "_clock"):
            sess._clock = lambda: audio_cursor_s

        events_log: list[dict[str, Any]] = []
        proc_times_ms: list[float] = []

        for off in range(0, len(pcm), chunk_bytes):
            chunk = pcm[off : off + chunk_bytes]
            audio_cursor_s += (len(chunk) / 2) / 16000.0
            t0 = time.perf_counter()
            evs = sess.feed_pcm16(chunk)
            proc_ms = (time.perf_counter() - t0) * 1000.0
            proc_times_ms.append(proc_ms)
            for ev in evs:
                rec = dict(ev)
                rec["audio_t_s"] = round(audio_cursor_s, 3)
                rec["cpu_ms"] = round(proc_ms, 2)
                events_log.append(rec)

        # Trailing 700ms silence + flush so final utterance endpoints cleanly
        sil_tail = bytes(int(16000 * 0.7) * 2)
        for off in range(0, len(sil_tail), chunk_bytes):
            audio_cursor_s += 0.032
            evs = sess.feed_pcm16(sil_tail[off : off + chunk_bytes])
            for ev in evs:
                rec = dict(ev)
                rec["audio_t_s"] = round(audio_cursor_s, 3)
                events_log.append(rec)
        for ev in sess.flush():
            rec = dict(ev)
            rec["audio_t_s"] = round(audio_cursor_s, 3)
            events_log.append(rec)

        finals = [e for e in events_log if e.get("type") == "final" and e.get("text")]
        partials = [e for e in events_log if e.get("type") == "partial" and e.get("text")]

        # Measure barge-in detection latency on expected barge-in utterances ("哦不对")
        bargein_latencies_ms: list[float] = []
        for tl in sc["timeline"]:
            if tl["expect_intent"] == "barge_in":
                onset_s = tl["start_s"]
                end_s = tl["end_s"]
                # Find earliest partial or final mentioning barge-in after onset_s
                hits = [
                    e for e in events_log
                    if e.get("type") in ("partial", "final")
                    and e["audio_t_s"] >= onset_s - 0.05
                    and e["audio_t_s"] <= end_s + 1.2
                    and _is_bargein_text(e.get("text", ""))
                ]
                if hits:
                    bargein_latencies_ms.append(round((hits[0]["audio_t_s"] - onset_s) * 1000.0, 1))

        total_cpu_ms = sum(proc_times_ms)
        audio_dur_ms = (len(pcm) / 2) / 16.0
        rtf = total_cpu_ms / max(1.0, audio_dur_ms)

        scenario_reports.append({
            "scenario_id": sc["id"],
            "tempo": sc["tempo"],
            "expected_utterances": len(sc["timeline"]),
            "detected_finals": len(finals),
            "detected_partials": len(partials),
            "rtf": round(rtf, 4),
            "p95_chunk_cpu_ms": round(sorted(proc_times_ms)[int(0.95 * len(proc_times_ms))], 2),
            "bargein_post_speech_ms": bargein_latencies_ms,
            "finals": [{"t_s": e["audio_t_s"], "text": e["text"]} for e in finals],
            "sample_partials": [{"t_s": e["audio_t_s"], "text": e["text"]} for e in partials[:12]],
        })
        print(
            f"  [ASR {backend:10s}] {sc['id']:42s}: finals={len(finals)}/{len(sc['timeline'])} "
            f"RTF={rtf:.4f} bargein_lat={bargein_latencies_ms}ms | {[e['text'] for e in finals]}",
            flush=True,
        )

    return {
        "backend": backend,
        "backend_name": stt.backend_name,
        "scenarios": scenario_reports,
    }


def _make_dummy_browser_frame(state_label: str) -> Image.Image:
    img = Image.new("RGB", (640, 360), (15, 23, 42))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 640, 36], fill=(30, 41, 59))
    d.text((16, 10), f"Linux Browser State: {state_label}", fill=(248, 250, 252))
    return img


def run_hybrid_kv_policy_on_asr(
    model_dir: str,
    manifest: dict,
    asr_report: dict,
) -> dict[str, Any]:
    """Feed the REAL noisy streaming ASR finals into White-Box Qwen3.5-4B Append-Only HybridCache."""
    gc.collect()
    torch.cuda.empty_cache()
    engine = QwenHybridKVEngine(model_dir, cruise_pixels=262144, dtype=torch.bfloat16, use_vision_graph=True)

    sys_prompt = (
        "You are a full-duplex voice-driven Linux browser control agent watching live screenshots.\n"
        "For each new user voice utterance and screenshot, reply with EXACTLY ONE command line:\n"
        "- OPEN_BROWSER              (launch/open the browser)\n"
        "- OPEN_URL <https://...>    (navigate to the website requested by the user)\n"
        "- CLOSE_TABS                (close all open browser tabs)\n"
        "- CLOSE_BROWSER             (close/quit the browser completely)\n"
        "- WAIT                      (user said '哦不对'/'不对'/'停'/'等等' to interrupt, or nothing to do)\n"
        "- DONE                      (the requested state is already visible on screen)\n"
        "CRITICAL RULES:\n"
        "1. If a single utterance contains a self-correction (e.g. '打开A，哦不对，打开B'), "
        "IGNORE the retracted first part (A) and execute ONLY the corrected final intent (B).\n"
        "2. Output ONLY the single command line with no extra commentary."
    )

    scen_by_id = {sc["id"]: sc for sc in manifest["scenarios"]}
    results: list[dict[str, Any]] = []
    total_correct = 0
    total_expected = 0

    stop_ids = {engine._tok_im_end}
    if isinstance(engine.tokenizer.eos_token_id, int):
        stop_ids.add(engine.tokenizer.eos_token_id)

    for srep in asr_report["scenarios"]:
        sc = scen_by_id[srep["scenario_id"]]
        session = engine.init_session(sc["title"], system_prompt=sys_prompt)
        browser_state = "CLOSED"
        turns: list[dict[str, Any]] = []

        for idx, fin in enumerate(srep["finals"]):
            utt = fin["text"]
            img = _make_dummy_browser_frame(browser_state)
            step_prompt = (
                f"Frame {idx + 1}. Last action: {session.last_action_str}. "
                f"Latest user voice transcript: \"{utt}\"\n"
                "Inspect the screenshot + transcript and output ONE command line."
            )
            last_h, _, tel, _, _ = engine.append_frame_step(session, img, step_prompt, pixel_budget=engine.cruise_pixels)
            t0 = time.perf_counter()
            gen_ids: list[int] = []
            with torch.inference_mode():
                nxt = int(engine.lm_head(last_h)[0].argmax(dim=-1).item())
                for _ in range(18):
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    h_step, session.cache, session.seq_len, session.pos_cursor = engine._forward_chunk(
                        torch.tensor([[nxt]], dtype=torch.long),
                        vis_features=None,
                        grid=None,
                        cache=session.cache,
                        seq_offset=session.seq_len,
                        pos_cursor=session.pos_cursor,
                    )
                    if "\n" in engine.tokenizer.decode(gen_ids, skip_special_tokens=True):
                        break
                    nxt = int(engine.lm_head(h_step[:, -1, :])[0].argmax(dim=-1).item())
            dec_ms = (time.perf_counter() - t0) * 1000.0
            raw_cmd = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip()
            engine.queue_action_commit(session, "", last_action_label=raw_cmd or "WAIT")
            intent = _canonical_intent_from_cmd(raw_cmd)

            # Update virtual screen label strictly from action taken
            if intent == "open_browser":
                browser_state = "OPEN (blank tab)"
            elif intent == "open_bilibili":
                browser_state = "OPEN (bilibili.com)"
            elif intent == "open_xhs":
                browser_state = "OPEN (xiaohongshu.com)"
            elif intent == "close_all_tabs":
                browser_state = "OPEN (0 tabs)"
            elif intent == "close_browser":
                browser_state = "CLOSED"

            turns.append({
                "asr_text": utt,
                "model_cmd": raw_cmd,
                "intent": intent,
                "total_ms": round(tel.vit_ms + tel.prefill_ms + dec_ms, 2),
                "deltanet_mem_mb": tel.deltanet_mem_mb,
                "full_attn_kv_mb": tel.full_attn_kv_mb,
                "seq_len": tel.seq_len,
            })

        # Compare predicted intent sequence against ground-truth timeline intents
        gt_intents = [
            "open_xhs" if tl["expect_intent"] == "open_xhs_self_corrected" else tl["expect_intent"]
            for tl in sc["timeline"]
        ]
        pred_intents = [t["intent"] for t in turns]
        # Exact sequence match or step-by-step aligned count
        aligned_ok = sum(1 for g, p in zip(gt_intents, pred_intents) if g == p)
        total_correct += aligned_ok
        total_expected += len(gt_intents)
        exact_match = (pred_intents == gt_intents)
        med_ms = round(statistics.median([t["total_ms"] for t in turns]), 2) if turns else 0.0
        results.append({
            "scenario_id": sc["id"],
            "tempo": sc["tempo"],
            "gt_intents": gt_intents,
            "pred_intents": pred_intents,
            "step_acc": f"{aligned_ok}/{len(gt_intents)}",
            "exact_sequence_match": exact_match,
            "p50_policy_ms": med_ms,
            "deltanet_mem_mb": turns[-1]["deltanet_mem_mb"] if turns else 0.0,
            "turns": turns,
        })
        print(
            f"  [HybridKV Policy on {asr_report['backend']}] {sc['id']:42s}: "
            f"exact={exact_match} acc={aligned_ok}/{len(gt_intents)} p50={med_ms}ms | pred={pred_intents}",
            flush=True,
        )

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "asr_backend": asr_report["backend"],
        "overall_step_acc": round(total_correct / max(1, total_expected), 4),
        "exact_scenarios": sum(1 for r in results if r["exact_sequence_match"]),
        "total_scenarios": len(results),
        "scenarios": results,
    }


def run_qwen_omni_native_audio_benchmark(model_dir: str, dataset_dir: Path, manifest: dict) -> dict[str, Any]:
    """Test Qwen2.5-Omni-3B native raw-audio-to-command (ZERO ASR!) across all clips, tempos, and compound splice."""
    import soundfile as sf
    from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    gc.collect()
    torch.cuda.empty_cache()
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")

    prompt_text = (
        "You are a Chinese voice-command router for a Linux web browser. "
        "Listen carefully to the audio clip and output ONLY ONE plain command (no bullet, no markdown, no explanation):\n"
        "OPEN_BROWSER (if user says 打开浏览器)\n"
        "OPEN_URL https://www.bilibili.com (if user asks to open Bilibili / 哔哩哔哩)\n"
        "OPEN_URL https://www.xiaohongshu.com (if user asks to open Xiaohongshu / 小红书)\n"
        "CLOSE_TABS (if user asks to close all tabs / 关闭所有tab)\n"
        "CLOSE_BROWSER (if user asks to close the browser / 关闭浏览器)\n"
        "WAIT (if user says 哦不对 / 不对 / 停 to interrupt or cancel)\n"
        "If the speaker corrects themselves in one sentence (e.g. says Bilibili then 哦不对 then Xiaohongshu), output ONLY the final corrected command."
    )

    test_items: list[tuple[str, str, Path, str]] = []
    # Test all 6 clips across 0.85x, 1.00x, 1.30x, 1.40x + the zero-pause compound self-correction clip!
    for tempo_tag in ("0.85x", "1.00x", "1.30x", "1.40x"):
        for key, tv in manifest["clips_by_tempo"].items():
            gt = "barge_in" if key == "oh_no" else key
            test_items.append((f"{key}@{tempo_tag}", tempo_tag, dataset_dir / tv[tempo_tag]["path"], gt))
    test_items.append((
        "compound_bilibili_ohno_xhs@1.00x",
        "1.00x (spliced)",
        dataset_dir / manifest["compound_clip"]["path"],
        "open_xhs",
    ))

    records: list[dict[str, Any]] = []
    for name, tempo_tag, wav_path, gt_intent in test_items:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 16000
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
        # Cast floating tensors to bfloat16 where appropriate
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(dtype=torch.bfloat16)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        raw_out = processor.tokenizer.decode(gen, skip_special_tokens=True).strip().splitlines()[0].strip()
        pred_intent = _canonical_intent_from_cmd(raw_out)
        ok = (pred_intent == gt_intent)
        records.append({
            "item": name,
            "tempo": tempo_tag,
            "gt_intent": gt_intent,
            "pred_intent": pred_intent,
            "raw_out": raw_out,
            "correct": ok,
            "latency_ms": round(ms, 2),
        })
        print(f"  [Qwen2.5-Omni-3B Native Audio] {name:34s}: ok={ok!s:5s} ({ms:6.1f}ms) gt={gt_intent:14s} pred={pred_intent:14s} raw='{raw_out}'", flush=True)

    correct = sum(1 for r in records if r["correct"])
    p50_ms = round(statistics.median([r["latency_ms"] for r in records]), 2)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": model_dir,
        "correct": correct,
        "total": len(records),
        "accuracy": round(correct / max(1, len(records)), 4),
        "p50_latency_ms": p50_ms,
        "records": records,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 5: Voice Streaming ASR + HybridKV + Native Omni Audio Benchmark")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--qwen35", default="/data/models/Qwen3.5-4B")
    ap.add_argument("--omni", default="/data/models/Qwen2.5-Omni-3B")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ds_dir = Path(args.dataset)
    manifest = json.loads((ds_dir / "manifest.json").read_text())

    report: dict[str, Any] = {
        "stage": "stage5_voice_asr_hybridkv_vs_omni",
        "gpu": torch.cuda.get_device_name(0),
        "asr_benchmarks": {},
        "hybrid_kv_policy_eval": {},
        "qwen_omni_native_audio": {},
    }

    print("=== Part 1: openskydive Native Streaming ASR (SenseVoice vs Streaming Paraformer) ===", flush=True)
    for b in ("sensevoice", "paraformer"):
        report["asr_benchmarks"][b] = run_streaming_asr_benchmark(ds_dir, manifest, b)

    print("=== Part 2: White-Box Qwen3.5-4B HybridCache Policy on Real Noisy Streaming ASR ===", flush=True)
    for b in ("sensevoice", "paraformer"):
        report["hybrid_kv_policy_eval"][b] = run_hybrid_kv_policy_on_asr(args.qwen35, manifest, report["asr_benchmarks"][b])

    print("=== Part 3: Native Audio-Tower Qwen2.5-Omni-3B (Zero ASR) ===", flush=True)
    report["qwen_omni_native_audio"] = run_qwen_omni_native_audio_benchmark(args.omni, ds_dir, manifest)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"=== Stage 5 complete -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
