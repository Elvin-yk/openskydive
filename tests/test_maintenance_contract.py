"""Offline checks for the maintained path, without devices, model downloads or network calls."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from openskydive.cli import build_parser
from openskydive.config import PROVIDER_DEFAULTS
from openskydive.protocol.actions_v2 import NORM_MAX, NORM_MIN

ROOT = Path(__file__).resolve().parents[1]
GUIDES = (
    "README.md",
    "QUICKSTART.md",
    "AGENTS.md",
    "CLAUDE.md",
    "desktop/README.md",
    "assets/README.md",
    "examples/tasks.md",
    "training/README.md",
    *(f"docs/{page.name}" for page in sorted((ROOT / "docs").glob("*.md"))),
)


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_agent_entry_points_share_development_guidelines():
    entry = read("CLAUDE.md")
    assert "@AGENTS.md" in entry.splitlines()
    policy = read("AGENTS.md")
    for guide in (policy, entry):
        assert guide.index("docs/ARCHITECTURE.md") < guide.index("docs/ROUTES.md") < guide.index("docs/ROADMAP.md")
    for contract in ("Turn-based inference", "Continuous sessions", "actions.v2", "vision_only", "English"):
        assert contract in policy


def test_maintenance_guide_links_and_index():
    for name in GUIDES:
        for url in re.findall(r"\]\(([^)\s]+)\)", read(name)):
            path = url.split("#", 1)[0]
            if not path or path.startswith(("https://", "http://", "mailto:")):
                continue
            target = ((ROOT / name).parent / path).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), f"{name} -> {url}"
    index = read("docs/README.md")
    for page in (ROOT / "docs").glob("*.md"):
        if page.name != "README.md":
            assert f"({page.name})" in index, f"Index the purpose and status of {page.name}"


def test_registered_providers_have_one_declared_maintenance_role():
    rows = re.findall(
        r"^\| `([^`]+)` \| (Baseline|Compatible|Experimental|Test) \|",
        read("docs/ROUTES.md"),
        flags=re.MULTILINE,
    )
    assert len(rows) == len(dict(rows)), "Provider classified twice"
    assert set(dict(rows)) == set(PROVIDER_DEFAULTS)
    assert [name for name, role in rows if role == "Baseline"] == ["sglang"]
    assert dict(rows)["mock"] == "Test"


def test_quickstart_uses_the_real_parser_and_isolates_model_trials(capsys):
    # Parse the commands directly so changed flags cannot leave a stale onboarding path.
    parser = build_parser()
    commands = [
        shlex.split(line)[3:]
        for line in read("QUICKSTART.md").splitlines()
        if line.startswith("python -m openskydive ")
    ]
    # argparse prints help and exits before returning a namespace.
    run_help = ["run", "--help"]
    assert run_help in commands
    with pytest.raises(SystemExit) as help_exit:
        parser.parse_args(run_help)
    assert help_exit.value.code == 0 and "--profile" in capsys.readouterr().out
    examples = [parser.parse_args(args) for args in commands if args != run_help]
    servers = [item for item in examples if item.command == "gateway"]
    assert len(servers) == 4 and all(s.host == "127.0.0.1" for s in servers)
    gateway, = [s for s in servers if s.provider == "sglang"]
    omni, = [s for s in servers if s.provider == "local-omni" and not s.compact]
    v4, = [s for s in servers if s.provider == "local-omni" and s.compact]
    speech, = [s for s in servers if s.stt_only]
    assert omni.no_stt and omni.preload and omni.adapter.endswith("lora-v2")
    assert omni.kv_mode == "prefix" and omni.image_max_pixels == 262144
    assert v4.kv_mode == "prefix" and v4.image_max_pixels == 2359296
    assert v4.model.endswith("compact-v2-thinker-fp16") and v4.adapter.endswith("v4-1080-lora")
    assert v4.no_stt and v4.preload and v4.port == omni.port
    assert speech.stt_backend == "sensevoice" and speech.preload
    assert (omni.port, speech.port) == (17880, 17881)
    assert gateway.host == "127.0.0.1"
    assert (gateway.provider, gateway.model) == ("sglang", "local-omni")
    assert gateway.sglang_format == "compact" and gateway.sglang_constrained
    assert gateway.sglang_coord_space == "norm1000" and (NORM_MIN, NORM_MAX) == (0, 999)
    assert gateway.kv_mode == "single" and gateway.stt_backend == "off"
    trials = [item for item in examples if item.command == "run" and not item.demo]
    for trial in trials:
        assert trial.virtual and trial.vision_only and trial.json and not trial.yes and not trial.realtime
        assert trial.max_steps and 0 < trial.max_steps <= 6
    step, = [trial for trial in trials if trial.profile == "step"]
    live, = [trial for trial in trials if trial.profile == "continuous"]
    assert live.gateway_url == f"{omni.host}:{omni.port}"
    assert step.profile == "step" and step.gateway_url == f"{gateway.host}:{gateway.port}"
    direct, = [trial for trial in trials if not trial.gateway_url]
    assert (direct.provider, direct.model) == ("deepseek", "deepseek-flash")
    assert direct.base_url == "https://api.deepseek.com/chat/completions"
    assert direct.api_key_env == "DEEPSEEK_API_KEY" and not direct.api_key and not direct.profile
    scripts = json.loads(read("desktop/package.json"))["scripts"]
    assert "OPENSKYDIVE_MODE=virtual" in scripts["start:virtual"]
    assert "OPENSKYDIVE_VISION_ONLY=1" in scripts["start:virtual"]
    assert "OPENSKYDIVE_MODE=demo" in scripts["start:demo"]


def test_unverified_legacy_media_stay_out_of_product_guides():
    legacy = re.compile(r"(?:demo(?:-star)?\.(?:gif|mp4)|screenshot-(?:approval|demo)\.png)\b", re.I)
    for name in ("README.md", "QUICKSTART.md", "desktop/README.md"):
        assert not legacy.search(read(name)), name


def test_route_guide_and_structured_evidence_are_consistent():
    from statistics import median

    from openskydive.routing import VOICE_INPUTS

    guide = read("docs/ROUTES.md")
    assert all(f"`{voice}`" in guide for voice in VOICE_INPUTS)
    assert "python -m benchmarks.turn_smoke" in read("QUICKSTART.md")
    artifact = "benchmarks/2026-12-16-architecture-a.json"
    assert artifact in read("docs/EVALUATION.md")
    report = json.loads(read(artifact))
    for run in report["runs"]:
        for route, summary in run["summary"].items():
            trials = [t for t in run["samples"] if t["route"] == route]
            assert len(trials) == summary["count"] and sum(t["passed"] for t in trials) == summary["passes"]
            assert median(t["first_action_ms"] for t in trials) == summary["median_first_action_ms"]
            for trial in trials:
                assert trial["first_action_ms"] <= trial["done_ms"]
                assert not trial["passed"] or (
                    not trial["error_codes"] and not trial["human_requests"] and trial["status"] == "done"
                )
