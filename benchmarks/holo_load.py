"""Paired local Holo load test. Only synthetic RGB frames leave the virtual app."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import secrets
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

import aiohttp
from aiohttp.test_utils import TestServer

from benchmarks.continuous_smoke import SIZE, scene
from benchmarks.load_panel import client, ms
from benchmarks.run_info import revision
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.holo_visual import HoloVllmAdapter
from openskydive.gateway.stt import GatewaySTT

MODEL = "holo-3.1-4b"
COUNTERS = ("request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds",
            "time_to_first_token_seconds", "e2e_request_latency_seconds")
GAUGES = ("kv_cache_usage_perc", "num_requests_waiting", "num_requests_running")


def metrics(text: str) -> dict[str, float]:
    """Strip labels and ignore all metrics other than the selected engine counters."""
    values = {}
    allowed = {*GAUGES, *(k + suffix for k in COUNTERS for suffix in ("_count", "_sum"))}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key, _, value = line[5:].rpartition(" ")
        name = key.partition("{")[0]
        if name not in allowed:
            continue
        try:
            n = float(value)
        except ValueError:
            continue
        if math.isfinite(n) and n >= 0:
            values[name] = values.get(name, 0.0) + n
    return values


def delta(before: dict, after: dict) -> dict:
    """These are global per-inference-call totals, never per-client timings."""
    result = {}
    for name in COUNTERS:
        count, seconds = name + "_count", name + "_sum"
        if not all(key in reading for key in (count, seconds) for reading in (before, after)):
            continue
        n = after[count] - before[count]
        elapsed = after[seconds] - before[seconds]
        if n > 0 and float(n).is_integer() and elapsed >= 0:
            result[name.removesuffix("_seconds")] = {"n": int(n), "total_ms": round(elapsed * 1000, 3)}
    return result


async def scrape(http, url):
    try:
        async with http.get(url, allow_redirects=False) as response:
            if response.status == 200:
                return metrics(await response.text())
    except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeError):
        pass
    return {}


class Trace:
    """Attach timing observers to a single session, without modifying its inputs or results."""

    def __init__(self, session):
        self.prefetched = asyncio.Event()
        self.calls = []
        self.turns = []
        self.encodes = []
        complete, decide, prepare = session._complete, session.decide, session.prepare

        async def record_call(frame, prompt, limit, choices=""):
            start = perf_counter()
            row = {"prefetch": limit == 1}
            self.calls.append(row)
            try:
                result = await complete(frame, prompt, limit, choices)
                row.update(inputs=result.inputs, outputs=result.outputs, cached=result.cached)
                if row["prefetch"]:
                    self.prefetched.set()
                return result
            finally:
                row["ms"] = ms(start)

        async def record_prepare(frame, *, speculative):
            start = perf_counter()
            block = await prepare(frame, speculative=speculative)
            self.encodes.append({"ms": ms(start), "speculative": speculative})
            return block

        async def record_turn(block, req):
            start = perf_counter()
            try:
                return await decide(block, req)
            finally:
                self.turns.append(ms(start))

        session._complete, session.prepare, session.decide = record_call, record_prepare, record_turn

    def report(self):
        return {"calls": self.calls, "decide_ms": self.turns, "prepare": self.encodes}


class Measured(HoloVllmAdapter):
    def __init__(self, url):
        super().__init__(url, MODEL)
        self.traces = {}

    async def open(self, cfg):
        session = await super().open(cfg)
        self.traces[cfg.session_id] = Trace(session)
        return session


async def prefetch(instance, adapter):
    start = perf_counter()
    live = await instance.engine.open_media(listening=False)
    session_id = live.client.session_id
    await asyncio.wait_for(adapter.traces[session_id].prefetched.wait(), 25)
    return ms(start)


async def together(tasks):
    """Drain every participant, including on failure, before closing the server."""
    running = [asyncio.create_task(work) for work in tasks]
    try:
        return await asyncio.gather(*running)
    finally:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)


async def wave(url, token, adapter, profile, clients, index, changed):
    """Synchronize submission after any pre-roll. Always use a fresh session and cache salt."""
    adapter.traces.clear()
    async with AsyncExitStack() as stack:
        group = [await stack.enter_async_context(client(url, token, profile)) for _ in range(clients)]
        waits = [None] * clients
        if profile == "continuous":
            waits = await together(prefetch(c, adapter) for c in group)
        colors = [("blue", "red")[(index + j) % 2] for j in range(clients)]
        rows = await together(c.run(color, changed) for c, color in zip(group, colors))
    for c, row, wait in zip(group, rows, waits):
        trace = adapter.traces.pop(c.session_id, None)
        row.update(prefetch_ms=wait, trace=trace.report() if trace else None)
    return rows


async def run_block(http, adapter, server, token, profile, clients, *, seconds, pairs, save):
    url = str(server.make_url("/"))
    metrics_url = adapter.url.removesuffix("/v1") + "/metrics"
    started = perf_counter()
    begin = None
    index = -1
    # Warm up each arm. Alternate order between pairs and reverse the color per client.
    while begin is None or (perf_counter() - begin < seconds if seconds else index < pairs):
        if index == 0:
            begin = perf_counter()
        for changed in ((False, True) if index % 2 == 0 else (True, False)):
            before = await scrape(http, metrics_url)
            start = perf_counter()
            rows = await wave(url, token, adapter, profile, clients, index, changed)
            elapsed = ms(start)
            after = await scrape(http, metrics_url)
            record = {
                "profile": profile, "clients": clients, "pair": index, "changed": changed,
                "start_s": round(start - started, 3), "elapsed_ms": elapsed,
                "engine": delta(before, after),
                "gauges": {k: after[k] for k in GAUGES if k in after}, "rows": rows,
            }
            save(record)
            if all(r["status"] in {"timeout", "error"} and not r["proposal_ms"] for r in rows):
                raise RuntimeError("All clients lost inference. The failed wave is recorded.")
        index += 1
    return {"profile": profile, "clients": clients, "pairs": index, "seconds": round(perf_counter() - begin, 2)}


async def evaluate(adapter, profiles, clients, seconds, pairs, save):
    token = secrets.token_hex(20)
    registry = AdapterRegistry()
    registry.register(adapter)
    app = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"), auth_tokens={token})
    async with TestServer(app) as server, aiohttp.ClientSession(
        trust_env=False, timeout=aiohttp.ClientTimeout(total=2)
    ) as http:
        for profile in profiles:
            for count in clients:
                block = await run_block(http, adapter, server, token, profile, count,
                                        seconds=seconds, pairs=pairs, save=save)
                save({"block": block})


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="Loopback vLLM endpoint")
    parser.add_argument("--profiles", choices=("step", "continuous"), nargs="+", default=["step"])
    parser.add_argument("--clients", type=int, choices=(1, 2, 4), nargs="+", default=[1])
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--seconds", type=int, help="Measured seconds per profile and client count")
    limit.add_argument("--pairs", type=int, default=1, help="Paired trials per block (default 1)")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args(argv)
    if args.pairs < 1 or (args.seconds is not None and args.seconds < 1):
        parser.error("Use a positive duration or pair count.")
    return args


def main():
    args = options()
    adapter = Measured(args.url)
    with args.out.open("x", encoding="utf-8") as output:
        def save(data):
            output.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
            output.flush()
            if "block" in data:
                print(data["block"], flush=True)

        save({"meta": {
            **revision(), "level": "E2", "model": MODEL, "profiles": args.profiles, "clients": args.clients,
            "seconds": args.seconds, "pairs": None if args.seconds else args.pairs, "warmup_pairs": 1,
            "python": platform.python_version(), "os": [platform.system(), platform.version()],
            "size": SIZE, "frames": [hashlib.sha256(scene(i).tobytes()).hexdigest() for i in (0, 1)],
            "input": "keyboard", "runtime": "virtual", "gateway": "loopback", "vision_only": True,
        }})
        asyncio.run(evaluate(adapter, args.profiles, args.clients, args.seconds, args.pairs, save))
        save({"completed": True})


if __name__ == "__main__":
    main()
