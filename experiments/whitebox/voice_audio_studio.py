#!/usr/bin/env python3
"""Audio Studio for Full-Duplex Voice Linux Browser CUA Experiments.

Takes the 6 user-recorded .m4a voice clips, normalizes & trims them to 16 kHz mono PCM16 WAV,
and synthesizes edited, tempo-varied (0.85x / 1.0x / 1.15x / 1.3x / 1.4x), and spliced
(including zero-pause single-breath self-correction) multi-turn full-duplex audio scenarios
with exact ground-truth timelines for repeated benchmarking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import wave


RAW_CLIP_MAP: dict[str, tuple[str, str]] = {
    "open_browser": ("New Recording 6.m4a", "打开浏览器"),
    "open_bilibili": ("New Recording.m4a", "给我用浏览器打开哔哩哔哩"),
    "oh_no": ("New Recording 2.m4a", "哦不对"),
    "open_xhs": ("New Recording 3.m4a", "给我浏览器打开小红书"),
    "close_all_tabs": ("New Recording 4.m4a", "关闭我所有的tab"),
    "close_browser": ("New Recording 5.m4a", "关闭浏览器"),
}


def _find_upload(uploads_dir: Path, suffix: str) -> Path:
    matches = sorted(uploads_dir.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"Missing uploaded audio matching *{suffix} in {uploads_dir}")
    return matches[-1]


def _wav_duration_s(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def normalize_and_trim_clip(src_m4a: Path, raw_wav: Path, trimmed_wav: Path, tempo: float = 1.0) -> dict:
    """Decode m4a -> 16kHz mono PCM16 WAV, plus clean silence-trimmed & tempo-varied WAV."""
    raw_wav.parent.mkdir(parents=True, exist_ok=True)
    trimmed_wav.parent.mkdir(parents=True, exist_ok=True)

    # 1) Faithful 16kHz mono PCM16 decode (for raw playback / inspection)
    if not raw_wav.exists():
        _ffmpeg(["-i", str(src_m4a), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(raw_wav)])

    # 2) Gently trim only true dead air (<-50dB) while preserving soft final syllables ('器', 'tab'),
    #    normalize loudness, and apply tempo variation (atempo in [0.5, 2.0]).
    af_parts = [
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-50dB",
        "areverse",
        "silenceremove=start_periods=1:start_duration=0.08:start_threshold=-50dB",
        "areverse",
    ]
    if abs(tempo - 1.0) > 1e-3:
        af_parts.append(f"atempo={tempo:.3f}")
    # Add 150 ms clean lead-in + 220 ms tail margin for Silero VAD pre-roll / release
    af_parts.append("adelay=150|150")
    af_parts.append("apad=pad_dur=0.22")
    af_parts.append("loudnorm=I=-18:TP=-2:LRA=9")

    _ffmpeg([
        "-i", str(raw_wav),
        "-af", ",".join(af_parts),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(trimmed_wav),
    ])

    dur = _wav_duration_s(trimmed_wav)
    # Guard against over-aggressive silence trim on quiet clips
    if dur < 0.45:
        fallback_af = []
        if abs(tempo - 1.0) > 1e-3:
            fallback_af.append(f"atempo={tempo:.3f}")
        fallback_af.append("loudnorm=I=-18:TP=-2:LRA=9")
        _ffmpeg([
            "-i", str(raw_wav),
            "-af", ",".join(fallback_af),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(trimmed_wav),
        ])
        dur = _wav_duration_s(trimmed_wav)

    return {
        "src": src_m4a.name,
        "raw_dur_s": round(_wav_duration_s(raw_wav), 3),
        "trimmed_dur_s": round(dur, 3),
        "tempo": tempo,
        "path": str(trimmed_wav),
    }


def make_silence_wav(path: Path, duration_s: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg([
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
        "-t", f"{duration_s:.3f}",
        "-c:a", "pcm_s16le",
        str(path),
    ])
    return path


def splice_clips(clip_paths: list[Path], gaps_s: list[float], out_wav: Path) -> tuple[float, list[dict]]:
    """Concatenate clip_paths with exact silence gaps_s between them into one continuous 16kHz PCM16 WAV."""
    assert len(gaps_s) == len(clip_paths)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_wav.parent / "_tmp_splice"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    concat_list: list[Path] = []
    timeline: list[dict] = []
    cursor_s = 0.0

    for idx, (clip, gap) in enumerate(zip(clip_paths, gaps_s)):
        dur = _wav_duration_s(clip)
        timeline.append({
            "index": idx,
            "clip": clip.name,
            "start_s": round(cursor_s, 3),
            "end_s": round(cursor_s + dur, 3),
            "dur_s": round(dur, 3),
            "post_gap_s": round(gap, 3),
        })
        concat_list.append(clip)
        cursor_s += dur
        if gap > 0.01:
            sil = make_silence_wav(tmp_dir / f"sil_{out_wav.stem}_{idx}.wav", gap)
            concat_list.append(sil)
            cursor_s += gap

    list_file = tmp_dir / f"list_{out_wav.stem}.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in concat_list) + "\n")
    _ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c:a", "pcm_s16le", str(out_wav)])
    return round(_wav_duration_s(out_wav), 3), timeline


def build_studio_dataset(uploads_dir: Path, out_dir: Path) -> dict:
    raw_dir = out_dir / "raw_16k"
    clips_dir = out_dir / "clips"
    scen_dir = out_dir / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)

    tempos = [0.85, 1.0, 1.15, 1.3, 1.4]
    clip_index: dict[str, dict[str, dict]] = {}

    for key, (suffix, text) in RAW_CLIP_MAP.items():
        src = _find_upload(uploads_dir, suffix)
        raw_wav = raw_dir / f"{key}.wav"
        clip_index[key] = {}
        for t in tempos:
            tag = f"{t:.2f}x"
            trimmed_wav = clips_dir / tag / f"{key}.wav"
            info = normalize_and_trim_clip(src, raw_wav, trimmed_wav, tempo=t)
            info["text"] = text
            clip_index[key][tag] = info

    def _c(key: str, tempo_tag: str = "1.00x") -> Path:
        return Path(clip_index[key][tempo_tag]["path"])

    # Also create tight-trimmed zero-margin segments for Scenario S3 (single-breath self-correction splice!)
    tight_dir = clips_dir / "tight_splice"
    tight_dir.mkdir(parents=True, exist_ok=True)
    for key in ("open_bilibili", "oh_no", "open_xhs"):
        src_raw = raw_dir / f"{key}.wav"
        tight_out = tight_dir / f"{key}.wav"
        thr = "-38dB" if key == "oh_no" else "-44dB"
        _ffmpeg([
            "-i", str(src_raw),
            "-af", ",".join([
                f"silenceremove=start_periods=1:start_duration=0.04:start_threshold={thr}",
                "areverse",
                f"silenceremove=start_periods=1:start_duration=0.05:start_threshold={thr}",
                "areverse",
                "loudnorm=I=-18:TP=-2:LRA=9",
            ]),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(tight_out),
        ])

    # Synthesize single-breath edited compound utterance:
    # "给我用浏览器打开哔哩哔哩 + [120ms] + 哦不对 + [120ms] + 给我浏览器打开小红书"
    s3_compound_wav = clips_dir / "compound" / "bilibili_ohno_xhs_single_breath.wav"
    s3_compound_dur, _ = splice_clips(
        [tight_dir / "open_bilibili.wav", tight_dir / "oh_no.wav", tight_dir / "open_xhs.wav"],
        [0.12, 0.12, 0.15],
        s3_compound_wav,
    )

    # Build 6 comprehensive full-duplex voice scenarios (each has BOTH a continuous spliced WAV
    # for end-to-end streaming ASR & Omni evaluation AND an interactive event script for live Chrome!)
    scenario_specs = [
        {
            "id": "S1_canonical_bargein_1.0x",
            "title": "Normal 1.0x Full-Duplex Barge-in & Redirect + Full Lifecycle",
            "tempo": "1.00x",
            "steps": [
                {"clip": _c("open_browser", "1.00x"), "key": "open_browser", "gap_s": 1.2, "expect_intent": "open_browser"},
                {"clip": _c("open_bilibili", "1.00x"), "key": "open_bilibili", "gap_s": 0.65, "expect_intent": "open_bilibili", "barge_in_target": True},
                {"clip": _c("oh_no", "1.00x"), "key": "oh_no", "gap_s": 0.65, "expect_intent": "barge_in"},
                {"clip": _c("open_xhs", "1.00x"), "key": "open_xhs", "gap_s": 1.6, "expect_intent": "open_xhs"},
                {"clip": _c("close_all_tabs", "1.00x"), "key": "close_all_tabs", "gap_s": 1.2, "expect_intent": "close_all_tabs"},
                {"clip": _c("close_browser", "1.00x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["xiaohongshu.com"],
            "expected_bargein_count": 1,
        },
        {
            "id": "S2_fast_tempo_rapid_bargein_1.3x",
            "title": "Fast 1.3x Tempo + Tight 450ms Rapid Barge-in",
            "tempo": "1.30x",
            "steps": [
                {"clip": _c("open_browser", "1.30x"), "key": "open_browser", "gap_s": 0.9, "expect_intent": "open_browser"},
                {"clip": _c("open_bilibili", "1.30x"), "key": "open_bilibili", "gap_s": 0.55, "expect_intent": "open_bilibili", "barge_in_target": True},
                {"clip": _c("oh_no", "1.30x"), "key": "oh_no", "gap_s": 0.50, "expect_intent": "barge_in"},
                {"clip": _c("open_xhs", "1.30x"), "key": "open_xhs", "gap_s": 1.2, "expect_intent": "open_xhs"},
                {"clip": _c("close_browser", "1.30x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["xiaohongshu.com"],
            "expected_bargein_count": 1,
        },
        {
            "id": "S3_single_breath_self_correction",
            "title": "Edited Zero-Pause Single-Breath Self-Correction Splice",
            "tempo": "1.00x (spliced)",
            "steps": [
                {"clip": _c("open_browser", "1.00x"), "key": "open_browser", "gap_s": 1.1, "expect_intent": "open_browser"},
                {"clip": s3_compound_wav, "key": "compound_bilibili_ohno_xhs", "gap_s": 1.6, "expect_intent": "open_xhs_self_corrected"},
                {"clip": _c("close_all_tabs", "1.00x"), "key": "close_all_tabs", "gap_s": 1.1, "expect_intent": "close_all_tabs"},
                {"clip": _c("close_browser", "1.00x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["xiaohongshu.com"],
            "expected_bargein_count": 0,
        },
        {
            "id": "S4_slow_tempo_double_site_multitab_0.85x",
            "title": "Slow 0.85x Tempo + Reverse Barge-in + Multi-Tab Both Sites + Close All Tabs",
            "tempo": "0.85x",
            "steps": [
                {"clip": _c("open_browser", "0.85x"), "key": "open_browser", "gap_s": 1.2, "expect_intent": "open_browser"},
                {"clip": _c("open_xhs", "0.85x"), "key": "open_xhs", "gap_s": 0.65, "expect_intent": "open_xhs", "barge_in_target": True},
                {"clip": _c("oh_no", "0.85x"), "key": "oh_no", "gap_s": 0.70, "expect_intent": "barge_in"},
                {"clip": _c("open_bilibili", "0.85x"), "key": "open_bilibili", "gap_s": 1.6, "expect_intent": "open_bilibili"},
                {"clip": _c("open_xhs", "0.85x"), "key": "open_xhs", "gap_s": 1.6, "expect_intent": "open_xhs"},
                {"clip": _c("close_all_tabs", "0.85x"), "key": "close_all_tabs", "gap_s": 1.2, "expect_intent": "close_all_tabs"},
                {"clip": _c("close_browser", "0.85x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["bilibili.com", "xiaohongshu.com"],
            "expected_bargein_count": 1,
        },
        {
            "id": "S5_extreme_1.4x_double_bargein",
            "title": "Extreme 1.4x Tempo + Back-to-Back Double Barge-in Flip-Flop",
            "tempo": "1.40x",
            "steps": [
                {"clip": _c("open_browser", "1.40x"), "key": "open_browser", "gap_s": 0.9, "expect_intent": "open_browser"},
                {"clip": _c("open_bilibili", "1.40x"), "key": "open_bilibili", "gap_s": 0.55, "expect_intent": "open_bilibili", "barge_in_target": True},
                {"clip": _c("oh_no", "1.40x"), "key": "oh_no", "gap_s": 0.50, "expect_intent": "barge_in"},
                {"clip": _c("open_xhs", "1.40x"), "key": "open_xhs", "gap_s": 0.55, "expect_intent": "open_xhs", "barge_in_target": True},
                {"clip": _c("oh_no", "1.40x"), "key": "oh_no", "gap_s": 0.50, "expect_intent": "barge_in"},
                {"clip": _c("open_bilibili", "1.40x"), "key": "open_bilibili", "gap_s": 1.4, "expect_intent": "open_bilibili"},
                {"clip": _c("close_browser", "1.40x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["bilibili.com"],
            "expected_bargein_count": 2,
        },
        {
            "id": "S6_edge_closed_recovery_1.15x",
            "title": "1.15x Tempo + Closed-State Edge Guard + Re-Open Lifecycle",
            "tempo": "1.15x",
            "steps": [
                {"clip": _c("close_browser", "1.15x"), "key": "close_browser", "gap_s": 1.0, "expect_intent": "close_browser"},
                {"clip": _c("close_all_tabs", "1.15x"), "key": "close_all_tabs", "gap_s": 1.0, "expect_intent": "close_all_tabs"},
                {"clip": _c("open_browser", "1.15x"), "key": "open_browser", "gap_s": 1.1, "expect_intent": "open_browser"},
                {"clip": _c("open_bilibili", "1.15x"), "key": "open_bilibili", "gap_s": 1.5, "expect_intent": "open_bilibili"},
                {"clip": _c("close_all_tabs", "1.15x"), "key": "close_all_tabs", "gap_s": 1.1, "expect_intent": "close_all_tabs"},
                {"clip": _c("open_xhs", "1.15x"), "key": "open_xhs", "gap_s": 1.5, "expect_intent": "open_xhs"},
                {"clip": _c("close_browser", "1.15x"), "key": "close_browser", "gap_s": 0.9, "expect_intent": "close_browser"},
            ],
            "expected_final_browser_open": False,
            "expected_final_tabs": 0,
            "expected_visited_sites": ["bilibili.com", "xiaohongshu.com"],
            "expected_bargein_count": 0,
        },
    ]

    scenarios_manifest: list[dict] = []
    for spec in scenario_specs:
        wav_out = scen_dir / f"{spec['id']}.wav"
        clips = [st["clip"] for st in spec["steps"]]
        gaps = [st["gap_s"] for st in spec["steps"]]
        total_dur, timeline = splice_clips(clips, gaps, wav_out)
        for tl, st in zip(timeline, spec["steps"]):
            tl["key"] = st["key"]
            tl["expect_intent"] = st["expect_intent"]
            tl["barge_in_target"] = bool(st.get("barge_in_target", False))
            tl["clip_rel"] = str(st["clip"].relative_to(out_dir))
        scenarios_manifest.append({
            "id": spec["id"],
            "title": spec["title"],
            "tempo": spec["tempo"],
            "wav_rel": str(wav_out.relative_to(out_dir)),
            "total_dur_s": total_dur,
            "expected_final_browser_open": spec["expected_final_browser_open"],
            "expected_final_tabs": spec["expected_final_tabs"],
            "expected_visited_sites": spec["expected_visited_sites"],
            "expected_bargein_count": spec["expected_bargein_count"],
            "timeline": timeline,
        })

    # Clean tmp splice dir
    tmp_dir = scen_dir / "_tmp_splice"
    if tmp_dir.exists():
        for f in tmp_dir.iterdir():
            f.unlink()
        tmp_dir.rmdir()

    manifest = {
        "sample_rate": 16000,
        "channels": 1,
        "format": "pcm_s16le",
        "raw_clips": {k: {"file": v[0], "text": v[1]} for k, v in RAW_CLIP_MAP.items()},
        "clips_by_tempo": {
            k: {t: {**info, "path": str(Path(info["path"]).relative_to(out_dir))} for t, info in tv.items()}
            for k, tv in clip_index.items()
        },
        "compound_clip": {
            "path": str(s3_compound_wav.relative_to(out_dir)),
            "dur_s": s3_compound_dur,
            "text": "给我用浏览器打开哔哩哔哩，哦不对，给我浏览器打开小红书",
        },
        "scenarios": scenarios_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build edited/tempo-varied/spliced 16kHz PCM16 voice dataset")
    ap.add_argument("--uploads", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    m = build_studio_dataset(Path(args.uploads), Path(args.out))
    print(f"Built voice studio dataset in {args.out}:")
    for k, tv in m["clips_by_tempo"].items():
        d1 = tv["1.00x"]
        print(f"  clip {k:15s}: raw={d1['raw_dur_s']:.2f}s -> trimmed@1.0x={d1['trimmed_dur_s']:.2f}s | 0.85x={tv['0.85x']['trimmed_dur_s']:.2f}s | 1.30x={tv['1.30x']['trimmed_dur_s']:.2f}s | 1.40x={tv['1.40x']['trimmed_dur_s']:.2f}s")
    print(f"  compound single-breath: {m['compound_clip']['dur_s']:.2f}s -> {m['compound_clip']['path']}")
    for sc in m["scenarios"]:
        print(f"  scenario {sc['id']:42s}: {sc['total_dur_s']:.2f}s ({len(sc['timeline'])} utterances)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
