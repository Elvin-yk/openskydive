"""Built HUD, daemon sockets and isolated applications. No physical audio or global input."""

import asyncio
import json
import os
import sys

import pytest

from benchmarks.hud_replay import hud, measure, start_speech

pytestmark = pytest.mark.skipif(os.getenv("OPENSKYDIVE_TEST_HUD") != "1", reason="Requires a built HUD and Playwright")


@pytest.mark.parametrize("mode", ["whisper", "stream"])
@pytest.mark.parametrize("reconnect", [False, True])
def test_open_socket_without_its_snapshot_cannot_start_input(monkeypatch, reconnect, mode):
    from openskydive.server import WsClient

    async def scenario():
        delivered = asyncio.Event()
        pending = []
        enqueue = WsClient.enqueue
        block = not reconnect

        def delayed(client, message):
            if block and message and message["type"] == "snapshot":
                pending.append((client, message))
                delivered.set()
                return
            enqueue(client, message)

        monkeypatch.setattr(WsClient, "enqueue", delayed)
        async with hud(mode=mode, wait_ready=reconnect) as test:
            page = test.page
            if reconnect:
                block = True
                await page.evaluate("rig.disconnect()")
            await asyncio.wait_for(delivered.wait(), 6)
            await page.wait_for_function("rig.toggle && rig.sockets.at(-1).readyState === WebSocket.OPEN")
            await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            await page.evaluate("rig.toggle()")
            locked = await page.evaluate("""() => ({
                text: document.querySelector(".pill-input").disabled,
                voice: document.querySelector(".mic-btn").disabled,
                microphones: rig.mediaRequests,
                audio: !!rig.audio,
                sent: rig.sent,
            })""")
            assert locked == dict(text=True, voice=True, microphones=0, audio=False, sent=[])
            assert not test.engine.active and not test.speech.bytes
            block = False
            assert len(pending) == 1
            enqueue(*pending.pop())
            await page.wait_for_function("document.querySelector('.mic-btn')?.disabled === false")
            assert await page.evaluate("rig.mediaRequests === 0 && !rig.audio && !rig.sent.length")
            await start_speech(test)
            assert await page.evaluate("rig.mediaRequests") == 1
            assert await page.evaluate("!!rig.audio") == (mode == "stream")
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("auto", [False, True])
def test_hud_review_edits_only_the_literal_and_writes_it_once(transport, auto, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))

    async def scenario():
        async with hud(transport, auto=auto) as test:
            if auto:
                await test.page.evaluate("rig.toggleRecording()")
                await test.page.get_by_text("Recording starts with the next task").wait_for()
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            transcript = "在记事本里输入南方82。"
            await test.speech.finish(transcript)
            if not auto:
                await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t", arg=transcript)
                assert not await test.page.evaluate("rig.sent.length")
                await test.draft.press("Enter")
            await test.review.wait_for()
            assert test.speech.bytes > 0 and not test.model.tasks
            assert await test.review.input_value() == "南方82。"
            await test.page.get_by_role("button", name="Remove period", exact=True).click()
            assert await test.review.input_value() == "南方82"
            await test.review.fill('unsafe"quote')
            assert await test.approve.is_disabled()
            await test.review.fill("北方  28")
            await test.approve.click()
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.desktop.notes_text == "北方  28" and not test.desktop.messages
            assert test.model.tasks and all("北方  28" in t and "南方" not in t for t in test.model.tasks)
            assert await test.page.evaluate("rig.sent") == ["task", "confirm"]
            assert await test.page.evaluate("rig.actions.filter(x => x !== 'done')") == ["type"]
            if auto:
                await test.page.wait_for_function("rig.events.includes('recording_saved')")
                [file] = tmp_path.glob("recordings/*/evidence.json")
                report = json.loads(file.read_text("utf-8"))
                assert report["corrections"] == [{"after": 0, "revision": 0, "kind": "text_edited"}]
                assert report["steps"][0]["attempted"] == {"type": "type"}
                assert report["terminal"]["verification"] == "unknown"
                assert all(t not in json.dumps(report, ensure_ascii=False) for t in ("南方", "北方"))
            else:
                assert not (tmp_path / "recordings").exists()

    asyncio.run(scenario())


def test_hud_recording_toggle_confirms_daemon_state_before_showing_success(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))

    async def scenario():
        async with hud() as test:
            await test.page.evaluate("rig.toggleRecording()")
            await test.page.get_by_text("Recording starts with the next task").wait_for()
            assert not test.engine.recording_active and test.engine.settings.record_trajectory
            assert not (tmp_path / "recordings").exists()
            task = asyncio.create_task(test.engine.run_task("in the team name field type rain", source="voice"))
            await test.review.wait_for()
            await test.page.locator(".orb-record-dot").wait_for()
            assert test.engine.recording_active
            await test.page.evaluate("rig.toggleRecording()")
            await test.page.locator(".orb-record-dot").wait_for(state="detached")
            assert not test.engine.recording_active and not test.engine.settings.record_trajectory
            await test.decline.click()
            result = await asyncio.wait_for(task, 3)
            assert result["status"] == "stopped"
            await test.page.get_by_text("Dictation canceled. No text was entered.", exact=True).first.wait_for()
            assert not list((tmp_path / "recordings").glob("*/trajectory.jsonl"))
            assert not test.desktop.notes_text

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_hud_refusal_ends_at_the_rejected_step(transport):
    async def scenario():
        async with hud(transport) as test:
            test.engine.settings.policy = "strict"
            task = asyncio.create_task(test.engine.run_task('Type "draft"'))
            await test.decline.click()
            result = await asyncio.wait_for(task, 4)
            assert result["status"] == "stopped" and len(test.model.tasks) == 1
            assert not test.desktop.notes_text
            await test.page.get_by_text("You denied this step. The task has stopped.", exact=True).first.wait_for()
            assert not await test.decline.count()

    asyncio.run(scenario())


def test_rejected_selection_offers_only_the_spoken_task_for_manual_correction(monkeypatch):
    from unittest.mock import AsyncMock

    from controller_fixture import assisted

    async def scenario():
        async with hud() as test:
            engine = test.engine
            rt = engine.runtime
            engine.settings.vision_only = True
            engine.settings.policy = "permissive"
            controls = assisted(engine, rt)
            rt.execute = AsyncMock()

            async def respond(ctx):
                yield json.dumps({"actions": [{"type": "click", "x": 90, "y": 105, "label": "misleading"}]})

            monkeypatch.setattr(test.model, "stream_raw", respond)
            transcript = "Select North  Wind.txt without opening it."
            task = asyncio.create_task(engine.run_task(transcript, source="voice"))
            await test.page.get_by_text("Check the item to select", exact=True).wait_for(timeout=4000)
            description = await test.page.locator(".confirm-desc").inner_text()
            assert "North  Wind.txt" in description and "misleading" not in description
            await test.decline.click()
            assert (await asyncio.wait_for(task, 4))["status"] == "stopped"
            await test.page.get_by_role("button", name="Edit what I said", exact=False).click(timeout=4000)
            assert await test.draft.input_value() == transcript
            assert await test.page.evaluate("rig.sent") == ["confirm"]
            controls.observe.assert_not_awaited()
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_failed_clip_with_actionable_body_cannot_submit_or_fill_a_draft(transport):
    async def scenario():
        async with hud(mode="whisper", transport=transport, auto=True) as test:
            await start_speech(test)
            test.speech.transcript = "在记事本输入不应执行"
            test.speech.http_status = 307
            async with test.page.expect_response(lambda r: "/api/audio/transcribe" in r.url) as reply:
                await test.page.evaluate("rig.feed(0.4, 7); rig.feed(0, 23)")
            response = await reply.value
            assert response.status == 502 and not (await response.json())["text"]
            await test.page.get_by_text("Speech recognition failed", exact=False).first.wait_for()
            assert not await test.draft.input_value() and not await test.review.is_visible()
            assert not await test.page.evaluate("rig.sent.includes('task') || rig.actions.length")
            assert not test.model.tasks and not test.engine.active and not test.desktop.notes_text

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["stream", "whisper"])
def test_hud_onset_cancels_review_and_keeps_the_next_final_as_a_draft(mode):
    async def scenario():
        async with hud(mode=mode) as test:
            await start_speech(test)
            original = asyncio.create_task(test.engine.run_task("in the team name field type rain", source="voice"))
            await test.review.wait_for()
            test.speech.transcript = "Please use a different field"
            await test.page.evaluate("rig.feed(0.4, 2)")
            assert not original.done() and not await test.page.evaluate("rig.sent.length")
            await test.page.evaluate("rig.feed(0.4, 1)")
            result = await asyncio.wait_for(original, 3)
            assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
            await test.review.wait_for(state="hidden")
            if mode == "stream":
                await test.speech.finish(test.speech.transcript)
                await test.speech.peer.send_json({"type": "final", "text": "duplicate stale command"})
            else:
                await test.page.evaluate("rig.feed(0.4, 4); rig.feed(0, 23)")
            await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t",
                                              arg=test.speech.transcript)
            assert test.speech.bytes and not test.model.tasks and not test.desktop.notes_text
            assert await test.page.evaluate("rig.sent") == ["speech_interrupt"]
            assert await test.page.evaluate("rig.interrupts.length") == 1
            assert not test.engine.active

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["stream", "whisper"])
@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_hud_interruption_retires_late_model_output_and_rearms(mode, transport):
    # CPU contention on CI may delay a callback. Enforce outcomes and ordering
    # here. Report timing percentiles on a separate pinned local run.
    group = asyncio.run(measure(mode, transport, "inference", 2))
    assert group["summary"]["interrupts"] == group["summary"]["late_proposals"] == 2
    assert len(group["trials"]) == 2
    for row in group["trials"]:
        assert row["callback_to_ack_ms"] >= row["send_to_ack_ms"] >= 0


@pytest.mark.parametrize("mode", ["stream", "whisper"])
@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("phase", ["typing", "hold"])
def test_hud_interrupts_dispatched_input_in_a_real_page(mode, transport, phase):
    group = asyncio.run(measure(mode, transport, phase, 2))
    assert group["summary"]["interrupts"] == 2 and not group["summary"]["late_proposals"]
    for row in group["trials"]:
        assert row["callback_to_ack_ms"] >= row["send_to_ack_ms"] >= 0
        assert not row["extra_input"] and not row["missed_stop"]
        assert row["page_events"] == (["input:A"] if phase == "typing" else
                                      ["down:Control", "down:a", "up:a", "up:Control"])


def test_hud_denied_microphone_preserves_keyboard_input():
    async def scenario():
        async with hud() as test:
            await test.draft.fill('Type "Test keyboard"')
            await test.page.evaluate("rig.deny = true; rig.toggle()")
            await test.page.get_by_text("Couldn't start the microphone", exact=False).first.wait_for()
            assert await test.draft.input_value() == 'Type "Test keyboard"'
            assert not test.speech.bytes and not test.model.tasks
            await test.draft.press("Enter")
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.desktop.notes_text == "Test keyboard" and not test.desktop.messages
            assert await test.page.evaluate("rig.sent") == ["task"]

    asyncio.run(scenario())


@pytest.mark.parametrize("transcript,reason", [
    ("在记事本里面写入。", "dictation_incomplete"),
    ("SelectAmber without opening it.", "speech_target"),
    ("只選重計畫點TXT。", "speech_target"),
    ("把計時本當前文檔的所有文字替換成周五件。", "dictation_ambiguous"),
    ("在即時本中輸入,明天開會。", "dictation_ambiguous"),
    ("A pen second paragraph to the current Notepad document.", "dictation_ambiguous"),
    ("將計時本活動文盪的全部內容替換為藍天。", "dictation_ambiguous"),
    ("Do not submit the form.", "speech_fragment"),
    ("Do not submit. In the city field, Taipong Kong.", "speech_target"),
])
def test_hud_does_not_promote_a_fragment_or_its_continuation_to_a_second_task(transcript, reason):
    async def scenario():
        async with hud("gateway") as test:
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            await test.speech.finish(transcript)
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.engine.stop_reason == reason
            await test.page.get_by_role("button", name="Edit what I said", exact=False).wait_for()
            await test.speech.finish("North Sea.")
            await test.page.wait_for_function("document.querySelector('.pill-input').value === 'North Sea.'")
            assert await test.page.evaluate("rig.sent") == ["task"]
            assert not test.model.tasks and not test.desktop.notes_text
            await test.draft.fill("在记事本里输入North Sea。")
            await test.draft.press("Enter")
            await test.review.wait_for()
            assert await test.review.input_value() == "North Sea。"
            await test.decline.click()
            await test.page.wait_for_function("rig.events.filter(x => x === 'session_end').length === 2")
            assert await test.page.evaluate("rig.sent") == ["task", "task", "confirm"]
            assert not test.model.tasks and not test.desktop.notes_text

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["connection", "recognizer"])
def test_hud_closes_capture_on_transcription_failure_or_route_change(reason):
    async def scenario():
        async with hud() as test:
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            await test.speech.peer.send_json({"type": "partial", "text": "unfinished input"})
            if reason == "connection":
                assert await test.page.evaluate("""async () => (await fetch('/api/settings', {
                    method: 'PUT', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({voice_input: 'off'})
                })).ok""")
            else:
                await test.speech.peer.send_json({"type": "error", "code": "ambiguous_form", "error": "unclear"})
                await test.page.get_by_text("The form instruction contradicted itself", exact=False).first.wait_for()
            await test.page.wait_for_function("rig.stopped > 0 && !document.querySelector('.mic-btn.recording')")
            assert await test.page.evaluate("rig.mediaRequests") == 1
            assert not await test.page.evaluate("rig.sent.length")
            assert not test.engine.active and not test.model.tasks and not test.desktop.notes_text
            if reason == "connection":
                await test.page.reload()
                await test.page.locator(".mic-btn[title='Input is set to keyboard only']").wait_for()
                assert not await test.page.evaluate("rig.mediaRequests")

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["stop", "language", "silence", "none", "split", "empty", "noise", "redirect", "busy"])
def test_whole_file_hud_preflight_checks_uploaded_signal_and_sends_no_task(tmp_path, monkeypatch, case):
    import hashlib
    import io
    import wave
    from array import array

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from benchmarks.windows_apps import CASES, __main__ as cli

    async def scenario():
        task = CASES[1]
        phrase = array("h", [-32768, -124, 0, 1700, 32767] * 3241).tobytes()
        silence = bytes(33000)
        # A nonzero transient is a valid WAV but cannot start a full utterance.
        pcm = {"silence": phrase + silence, "none": phrase[:100] + silence,
               "split": phrase + silence + phrase}.get(case, phrase)
        with wave.open(str(tmp_path / (task.id + ".wav")), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(pcm)
        received = []

        async def transcribe(request):
            assert request.headers["Authorization"] == "Bearer draft-test-only"
            data = await request.post()
            assert set(data) == ({"model", "file", "language"} if case == "language" else {"model", "file"})
            assert data["model"] == "whisper-1" and data.get("language") == ("zh" if case == "language" else None)
            with data["file"].file as upload, wave.open(io.BytesIO(upload.read()), "rb") as audio:
                received.append(audio.readframes(audio.getnframes()))
            if case == "redirect":
                return web.Response(status=307, headers={"Location": "/different"})
            if case == "busy":
                return web.json_response({"error": "private service detail"}, status=429)
            return web.json_response({"text": {"noise": "好", "empty": ""}.get(case, task.prompt)})

        app = web.Application()
        app.router.add_post("/gateway/v1/audio/transcriptions", transcribe)
        monkeypatch.setenv("OPENSKYDIVE_ASR_TOKEN", "draft-test-only")
        async with TestServer(app) as server:
            args, cases, clips = cli.options([
                "--check-speech", "--hud", "--asr-mode", "whisper", "--case", task.id,
                *(["--asr-language", "zh"] if case == "language" else []),
                "--speech-dir", str(tmp_path), "--asr", str(server.make_url("/gateway/v1")),
            ])
            report, passed = await cli.evaluate(args, cases, clips)
        row, = report["trials"]
        expected = {"none": "upload_count", "split": "upload_count", "empty": "final_count",
                    "noise": "draft", "redirect": "recognizer", "busy": "recognizer"}.get(case)
        assert row["failure"] == expected, row
        assert passed is (expected is None)
        assert report["asr_mode"] == "whisper" and report["mode"] == "check-hud-speech"
        assert report.get("asr_language") == ("zh" if case == "language" else None)
        assert report["summary"]["accepted_drafts"] == int(passed)
        assert len(received) == row["uploads"] == {"none": 0, "split": 2}.get(case, 1)
        if len(received) == 1:
            assert row["signal_matches"] and received[0].startswith(phrase)
            assert not any(received[0][len(phrase):])
            assert row["uploaded_sha256"] == hashlib.sha256(received[0]).hexdigest()
            assert row["uploaded_samples"] == len(received[0]) // 2
            assert row["request_ms"] >= 0
        if case == "silence":
            assert not row["pcm_matches"] and len(received[0]) < len(pcm)
        output = json.dumps(report, ensure_ascii=False)
        assert not any(s in output for s in ("draft-test-only", "private service detail", "127.0.0.1", task.prompt))

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("end", ["explicit", "silence", "transient"])
def test_whisper_retains_paused_clauses_in_one_unsent_draft(transport, end):
    async def scenario():
        async with hud(mode="whisper", transport=transport, auto=True) as test:
            await start_speech(test)
            text = "Do not submit the form. In the city field, type North Star."
            test.speech.transcript = text
            await test.page.evaluate("rig.feed(.4, 9); rig.feed(0, 20)")
            assert not test.speech.media.is_set()
            await test.page.evaluate("n => rig.feed(.4, n)", 1 if end == "transient" else 7)
            await test.page.evaluate("rig.toggle()" if end == "explicit" else "rig.feed(0, 23)")
            await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t", arg=text,
                                              timeout=5000)
            assert test.speech.bytes > 32000
            assert await test.page.evaluate("""performance.getEntriesByType('resource').filter(
                r => new URL(r.name).pathname === '/api/audio/transcribe').length""") == 1
            assert await test.page.evaluate("rig.sent") == []
            assert not test.engine.active and not test.desktop.notes_text and not test.model.tasks
            await test.draft.press("Enter")
            await test.review.wait_for()
            assert await test.review.input_value() == "North Star."
            await test.decline.click()
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert await test.page.evaluate("rig.sent") == ["task", "confirm"]
            assert not test.model.tasks and not test.desktop.notes_text

    asyncio.run(scenario())


def test_a_new_task_during_a_wav_pause_can_still_be_interrupted_on_resumed_speech():
    async def scenario():
        async with hud(mode="whisper", auto=True) as test:
            await start_speech(test)
            await test.page.evaluate("rig.feed(.4, 7); rig.feed(0, 17)")
            original = asyncio.create_task(test.engine.run_task("in the team name field type rain", source="voice"))
            await test.review.wait_for()
            test.speech.transcript = "Use a different field"
            await test.page.evaluate("rig.feed(.4, 2)")
            assert not original.done() and not await test.page.evaluate("rig.sent.length")
            await test.page.evaluate("rig.feed(.4, 1)")
            assert (await asyncio.wait_for(original, 4))["stop_reason"] == "speech_onset"
            await test.page.evaluate("rig.feed(.4, 4); rig.feed(0, 23)")
            await test.page.wait_for_function("t => document.querySelector('.pill-input').value === t",
                                              arg=test.speech.transcript, timeout=5000)
            assert await test.page.evaluate("rig.sent") == ["speech_interrupt"]
            assert not test.desktop.notes_text and not test.model.tasks

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("first", ["success", "failure"])
def test_wav_continuation_during_transcription_is_held_even_on_a_fresh_connection(monkeypatch, transport, first):
    from aiohttp import web
    from benchmarks.hud_replay import Speech

    async def scenario():
        pending, release, second = asyncio.Event(), asyncio.Event(), asyncio.Event()
        continuation = "Press Enter"
        uploads = []

        async def wav(self, request):
            uploads.append(len(await request.read()))
            if len(uploads) == 1:
                pending.set()
                await asyncio.wait_for(release.wait(), 5)
                return web.json_response({"text": "Do not submit the form."}, status=200 if first == "success" else 503)
            second.set()
            return web.json_response({"text": continuation})

        monkeypatch.setattr(Speech, "wav", wav)
        async with hud(mode="whisper", transport=transport, auto=True) as test:
            await start_speech(test)
            await test.page.evaluate("rig.feed(.4, 8); rig.feed(0, 26)")
            await asyncio.wait_for(pending.wait(), 3)
            await test.page.evaluate("rig.feed(.4, 8); rig.feed(0, 26)")
            assert len(uploads) == 1
            release.set()
            await asyncio.wait_for(second.wait(), 3)
            await test.page.wait_for_function("!document.querySelector('.mic-btn.busy')")
            assert await test.page.evaluate("rig.sent") == []
            assert await test.draft.input_value() == continuation
            assert len(uploads) == 2 and not test.model.tasks and not test.desktop.notes_text
            assert not test.engine.active

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["", "duplicate", "absent", "noise", "ambiguous", "other"])
def test_pcm_to_unsent_draft_through_built_hud_and_real_asr_proxy(monkeypatch, fault):
    from array import array

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from benchmarks.windows_apps import CASES, __main__ as cli

    async def scenario():
        case = CASES[1]
        # Deliberately span callback boundaries, both signs and both extrema.
        pcm = array("h", [-32768, -1312, 0, 3267, 32767] * 3261).tobytes()
        received = bytearray()
        final = "好" if fault == "noise" else "In the current Notepad document, type private transcript"

        async def stream(request):
            assert request.headers.get("Authorization") == "Bearer test-session-only"
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            await socket.send_json({"type": "ready", "sample_rate": 16000})
            async for msg in socket:
                if msg.type == web.WSMsgType.BINARY:
                    if not received:
                        await socket.send_json({"type": "vad", "speaking": True})
                    received.extend(msg.data)
                elif msg.type == web.WSMsgType.TEXT and json.loads(msg.data)["type"] == "flush":
                    await socket.send_json({"type": "vad", "speaking": False})
                    if fault in {"ambiguous", "other"}:
                        code = "ambiguous_entry" if fault == "ambiguous" else "private error"
                        await socket.send_json({"type": "error", "code": code})
                        continue
                    if fault != "absent":
                        await socket.send_json({"type": "final", "text": final})
                    if fault == "duplicate":
                        await socket.send_json({"type": "final", "text": "private duplicate"})
                    await socket.send_json({"type": "flushed"})
            return socket

        app = web.Application()
        app.router.add_get("/gateway/v1/audio/stream", stream)
        monkeypatch.setenv("OPENSKYDIVE_ASR_TOKEN", "test-session-only")
        async with TestServer(app) as recognizer:
            args, cases, _ = cli.options(["--case", case.id])
            args.hud = args.check_speech = True
            args.asr = str(recognizer.make_url("/"))
            report, passed = await cli.evaluate(args, cases, {case.id: pcm})
        assert report["mode"] == "check-hud-speech" and not passed
        row, = report["trials"]
        assert report["summary"]["pcm_matches"] == 1
        assert report["summary"]["accepted_drafts"] == int(not fault)
        assert report["summary"]["final_offset_ms"]["n"] == int(not fault)
        assert received[:len(pcm)] == pcm and not any(received[len(pcm):])
        assert row["pcm_matches"] and row["replay_ms"] >= 950
        expected = {"duplicate": "final_count", "absent": "final_count", "ambiguous": "ambiguous_entry",
                    "noise": "draft", "other": "recognizer"}.get(fault)
        assert row["failure"] == expected, row
        if not fault:
            assert row["draft_matches"] and row["agreement"] == "different" and row["flushed"]
            assert row["literal_exact"] is False
        output = json.dumps(report, ensure_ascii=False)
        assert not any(s in output for s in ("test-session-only", "private", "localhost", "127.0.0.1", case.prompt))

    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["text", "voice"])
def test_missing_assisted_control_offers_the_original_transcript_only_before_input(monkeypatch, source):
    from unittest.mock import AsyncMock

    from controller_fixture import assisted

    async def scenario():
        async with hud() as test:
            engine = test.engine
            rt = engine.runtime
            controls = assisted(engine, rt)
            engine.settings.vision_only = False
            rt.execute = AsyncMock()

            async def respond(ctx):
                yield json.dumps({"actions": [{"type": "click", "x": 90, "y": 105, "label": "Notes"}]})

            monkeypatch.setattr(test.model, "stream_raw", respond)
            transcript = "Select report 11 dot text without opening it."
            result = await asyncio.wait_for(engine.run_task(transcript, source=source), 6)
            assert result["status"] == "error"
            await test.page.get_by_text("Couldn't verify the target's name or state", exact=False).first.wait_for(timeout=4500)
            retry = test.page.get_by_role("button", name="Edit what I said", exact=False)
            if source == "voice":
                notice = test.page.locator(".notice-text")
                assert "spaces, hyphens and the file extension" in await notice.inner_text()
                assert await notice.evaluate("e => e.scrollHeight <= e.clientHeight + 1")
                await retry.click(timeout=4000)
                assert await test.draft.input_value() == transcript
                assert not await retry.count()
            else:
                assert not await retry.count()
            assert await test.page.evaluate("rig.sent") == []
            controls.observe.assert_awaited()
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("edit", [False, True], ids=["continuation", "manual"])
def test_hud_abstention_holds_continuations_and_selects_only_the_original_name(transport, edit):
    from openskydive.client.scope import STEP_ABSTENTION

    async def scenario():
        async with hud(transport) as test:
            test.model.gesture = {"type": "ask", "text": STEP_ABSTENTION}
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 4)
            request = 'Select "初稿📄.txt" without opening it.'
            await test.speech.finish(request)
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.engine.stop_reason == "step_abstained"
            retry = test.page.get_by_role("button", name="Edit what I said", exact=False)
            await retry.wait_for(timeout=4000)
            if edit:
                await retry.click()
                assert await test.draft.input_value() == request
                assert await test.draft.evaluate("e => e.value.slice(e.selectionStart, e.selectionEnd)") == "初稿📄.txt"
                await test.page.keyboard.insert_text("June.txt")
                assert await test.draft.input_value() == 'Select "June.txt" without opening it.'
            await test.speech.finish("press Enter")
            if edit:
                await test.page.get_by_text("已保留草稿", exact=False).first.wait_for(timeout=3500)
                assert await test.draft.input_value() == 'Select "June.txt" without opening it.'
            else:
                await test.page.wait_for_function("document.querySelector('.pill-input').value === 'press Enter'")
            assert await test.page.evaluate("rig.sent") == ["task"]
            assert await test.page.evaluate("rig.actions") == []
            assert len(test.model.tasks) == 1 and not test.desktop.notes_text

    asyncio.run(scenario())


async def _private_review(desktop, transport, operation):
    from benchmarks.windows_apps.extended import EXTENDED

    edits = {
        "insert": ("notepad-mixed", "In the current Notepad document, type North star five.",
                   "North star five.", "North  Star 5"),
        "append": ("notepad-append-line", "Append second line to the active Notepad document.",
                   "second line", "Second line."),
        "replace": ("notepad-replace-case", "Replace all text in the active Notepad document with mayday.",
                    "mayday.", "May Day"),
    }
    name = edits[operation][0] if operation in edits else "explorer-set2-4"
    case = next(case for case in EXTENDED if case.id == name)
    async with hud(transport, private_case=(desktop, case)) as test:
        surface = test.engine.runtime
        assert await surface.read() == case.initial
        await start_speech(test)
        await asyncio.wait_for(test.speech.media.wait(), 4)
        if operation in edits:
            _, transcript, draft, value = edits[operation]
            initial = surface.notepad_selection(surface.foreground_window_id())
            assert initial and initial.start == initial.end
            await test.speech.finish(transcript)
            await test.review.wait_for()
            text_id = test.engine._confirm_id
            assert text_id and await test.review.input_value() == draft
            await test.review.fill(value)
            assert await surface.read() == case.initial
            await test.approve.click()
            if operation == "replace":
                await test.page.get_by_text("Confirm replacing all text in Notepad", exact=True).wait_for()
                pending = test.engine._confirm_id
                assert pending and pending != text_id
                assert not test.engine.resolve_confirmation(True, text_id)
                assert "May Day" in await test.page.locator(".confirm-reason").first.inner_text()
                assert await test.approve.inner_text() == "Replace all text (Y)"
                assert await surface.read() == case.initial and await test.page.evaluate("rig.actions") == []
                assert surface.notepad_selection(initial.window) == initial
                if transport == "direct":
                    await test.approve.click()
                else:
                    await test.decline.focus()
                    await test.page.keyboard.press("y")
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.engine.session.text_verification == "matched", surface.diagnostics(test.engine)
            assert await test.page.evaluate("rig.sent") == ["task"] + ["confirm"] * (2 if operation == "replace" else 1)
            assert await test.page.evaluate("rig.actions") == (["type"] if operation == "insert" else ["key", "type"])
        else:
            damaged = "Select report 11 dot text without opening it."
            await test.speech.finish(damaged)
            await test.page.wait_for_function("rig.events.includes('session_end')")
            assert test.engine.session.status == "stopped"
            assert not test.model.tasks and not surface.clicked
            await test.page.get_by_role("button", name="Edit what I said", exact=False).click()
            assert await test.draft.input_value() == damaged
            assert await surface.read() == case.initial
            await test.page.keyboard.insert_text("report 11.txt")
            assert await test.draft.input_value() == "Select report 11.txt without opening it."
            assert await test.page.evaluate("rig.sent") == ["task"]
            await test.draft.press("Enter")
            await test.page.wait_for_function("rig.events.filter(e => e === 'session_end').length === 2")
            assert test.engine.session.control_verification == "matched", surface.diagnostics(test.engine)
            assert await test.page.evaluate("rig.sent") == ["task", "task"]
            assert await test.page.evaluate("rig.actions") == ["click"]
        assert test.engine.session.status == "done" and test.engine.session.source == "voice", surface.diagnostics(test.engine)
        assert not test.model.tasks and test.engine.session.planner == "l0"
        assert await surface.read() == case.expected


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("OPENSKYDIVE_TEST_BROWSER") != "1",
                    reason="Opt-in Windows private desktop")
@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("operation", ["insert", "append", "replace", "select"])
def test_built_hud_corrections_reach_private_windows_controls(transport, operation):
    from benchmarks.windows_private import run_isolated

    assert run_isolated(_private_review, transport, operation, timeout=58)


async def _choose_notepad_draft(desktop, transport, choice):
    from benchmarks.windows_apps import CASES

    case = next(c for c in CASES if c.id == "notepad-type-zh")
    async with hud(transport, private_case=(desktop, case)) as test:
        surface = test.engine.runtime
        await start_speech(test)
        await asyncio.wait_for(test.speech.media.wait(), 4)
        request = "在📔计时本中输入，明天开会。"
        await test.speech.finish(request)
        await test.page.wait_for_function("rig.events.includes('session_end')")
        prior = test.engine.session
        assert prior.status == "stopped" and prior.task == request
        choose = test.page.get_by_role("button", name="改为记事本 · 仅修改草稿")
        await choose.wait_for(timeout=3000)
        if choice == "manual":
            await test.page.get_by_role("button", name="Edit what I said", exact=False).click()
            assert await test.draft.input_value() == request
            assert await test.draft.evaluate("e => e.value.slice(e.selectionStart, e.selectionEnd)") == "📔计时本"
            await test.page.keyboard.insert_text("记事本")
        else:
            await choose.click()
            assert await test.draft.evaluate("e => e.value.slice(e.selectionStart, e.selectionEnd)") == "记事本"
        assert await test.draft.input_value() == request.replace("📔计时本", "记事本")
        assert not await choose.count()
        assert await test.page.evaluate("rig.sent") == ["task"]
        assert await surface.read() == case.initial and not test.model.tasks
        if choice == "changed":
            surface.editor_window_role = lambda *_: "other"
        await test.draft.press("Enter")
        if choice == "changed":
            await test.page.wait_for_function("rig.events.filter(e => e === 'session_end').length === 2")
            assert test.engine.session.status == "stopped" and test.engine.stop_reason == "dictation_target"
            assert not await test.page.evaluate("rig.actions.length")
            assert await surface.read() == case.initial and not test.model.tasks
            return
        await test.review.wait_for(timeout=4500)
        assert test.engine.session.source == "voice" and test.engine.session.id != prior.id
        assert await test.review.input_value() == "明天开会。"
        await test.page.get_by_role("button", name="Remove period").click()
        assert not await test.page.evaluate("rig.actions.length")
        await test.approve.click()
        await test.page.wait_for_function("rig.events.filter(e => e === 'session_end').length === 2")
        assert await test.page.evaluate("rig.sent") == ["task", "task", "confirm"]
        assert await test.page.evaluate("rig.actions") == ["type"]
        assert test.engine.session.status == "done" and not test.model.tasks
        assert await surface.read() == case.expected


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("OPENSKYDIVE_TEST_BROWSER") != "1",
                    reason="Opt-in Windows private desktop")
@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("choice", ["button", "manual", "changed"])
def test_spoken_destination_choice_only_edits_a_draft_before_fresh_submission(transport, choice):
    from benchmarks.windows_private import run_isolated

    assert run_isolated(_choose_notepad_draft, transport, choice, timeout=58)


async def _decline_replacement(desktop, reason):
    from unittest.mock import AsyncMock

    from benchmarks.windows_apps.extended import EXTENDED

    case = next(c for c in EXTENDED if c.id == "notepad-replace-zh")
    async with hud("direct", private_case=(desktop, case)) as test:
        surface = test.engine.runtime
        surface.execute = AsyncMock(wraps=surface.execute)
        before = surface.notepad_selection(surface.foreground_window_id())
        assert before and before.start == before.end and await surface.read() == case.initial
        await start_speech(test)
        await asyncio.wait_for(test.speech.media.wait(), 4)
        await test.speech.finish("把记事本当前文档的所有文字替换成周五见。")
        await test.review.fill("周五  上午")
        await test.approve.click()
        await test.page.get_by_text("Confirm replacing all text in Notepad", exact=True).wait_for()
        assert '"周五  上午"' in await test.page.locator(".confirm-reason").first.inner_text()
        pending = test.engine._confirm_id
        assert pending and not test.engine.resolve_confirmation(True, pending, voice_text="late")
        await test.decline.focus()
        await test.decline.blur()
        await test.page.keyboard.press("y")
        await test.approve.dispatch_event("click", {"detail": 2})
        # Neither a repeated click nor an unscoped key can make a second decision.
        assert await test.page.evaluate("rig.sent") == ["task", "confirm"]
        if reason == "speech":
            await test.page.evaluate("rig.feed(0.4, 3)")
        elif reason == "caret":
            surface.window.send(0x00B1, 1, 1)
            await test.approve.click()
        else:
            await test.decline.click()
        await test.page.wait_for_function("rig.events.includes('session_end')")
        assert test.engine.session.status in {"stopped", "error"}, surface.diagnostics(test.engine)
        assert not test.model.tasks
        assert not [call for call in surface.execute.await_args_list if call.args[0].type not in {"release", "noop"}]
        # The audit stream includes a denied proposal even though it never reached the dispatcher.
        actions = [event["data"] for event in test.engine.store.get_events(test.engine.session.id)
                   if event["type"] == "action"]
        if reason == "reject":
            assert len(actions) == 1 and actions[0]["denied"] and not actions[0]["ok"]
            assert actions[0]["action"]["keys"] == "ctrl+a"
        else:
            assert not actions
        assert not test.engine.resolve_confirmation(True, pending)
        assert await surface.read() == case.initial
        after = surface.notepad_selection(before.window)
        assert after and after.start == after.end == (1 if reason == "caret" else before.start)


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("OPENSKYDIVE_TEST_BROWSER") != "1",
                    reason="Opt-in Windows private desktop")
@pytest.mark.parametrize("reason", ["reject", "speech", "caret"])
def test_hud_spoken_replacement_requires_a_new_gesture_and_the_same_document(reason):
    from benchmarks.windows_private import run_isolated

    assert run_isolated(_decline_replacement, reason, timeout=58)


async def _retire_private_review(desktop, reason):
    from benchmarks.windows_apps import CASES

    case = next(c for c in CASES if c.app == "notepad" and c.initial.text)
    async with hud("gateway", private_case=(desktop, case)) as test:
        surface = test.engine.runtime
        assert await surface.read() == case.initial
        await start_speech(test)
        await asyncio.wait_for(test.speech.media.wait(), 4)
        await test.speech.finish("在记事本里输入北方28。")
        await test.review.wait_for()
        await test.review.fill("南方 82")
        pending = test.engine._confirm_id
        assert pending
        if reason == "selection":
            surface.window.send(0x00B1, 0, 1)  # EM_SETSEL in this private fixture only.
            await test.approve.click()
        elif reason == "speech":
            await test.page.evaluate("rig.feed(0.4, 3)")
        else:
            await test.decline.click()
        await test.page.wait_for_function("rig.events.includes('session_end')")
        await test.review.wait_for(state="hidden")
        assert test.engine.session.status == "stopped", _review_trace(test)
        assert test.engine.stop_reason == {
            "speech": "speech_onset", "selection": "dictation_target", "reject": "dictation_declined",
        }[reason], _review_trace(test)
        assert not test.engine.resolve_confirmation(True, pending, voice_text="late")
        assert not test.model.tasks and not await test.page.evaluate("rig.actions.length")
        assert await surface.read() == case.initial


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("OPENSKYDIVE_TEST_BROWSER") != "1",
                    reason="Opt-in Windows private desktop")
@pytest.mark.parametrize("reason", ["selection", "speech", "reject"])
def test_hud_review_cannot_overwrite_a_changed_or_retired_target(reason):
    from benchmarks.windows_private import run_isolated

    assert run_isolated(_retire_private_review, reason, timeout=58)

@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_hud_early_speech_edit_pins_session_and_preserves_every_other_character(transport):
    async def scenario():
        async with hud(transport) as test:
            request = "把📔草稿本当前文档的所有文字替换成周五见。"
            result = await asyncio.wait_for(test.engine.run_task(request, source="voice"), 5)
            assert result["stop_reason"] == "dictation_ambiguous"
            retry = test.page.get_by_role("button", name="Edit what I said", exact=False)
            await retry.wait_for(timeout=4000)
            await test.page.evaluate("""() => {
                const event = {type: "error", session_id: "old-task",
                    data: {code: "dictation_destination", spoken_draft: true, edit_range: [0, 1]}};
                rig.sockets.at(-1).dispatchEvent(new MessageEvent("message", {
                    data: JSON.stringify({type: "event", event}),
                }));
            }""")
            await retry.click(timeout=4000)
            assert await test.draft.input_value() == request
            assert await test.draft.evaluate("e => e.value.slice(e.selectionStart, e.selectionEnd)") == "📔草稿本"
            await test.page.keyboard.insert_text("记事本")
            assert await test.draft.input_value() == request.replace("📔草稿本", "记事本")
            assert await test.page.evaluate("rig.sent") == []
            assert not test.model.tasks and not test.desktop.notes_text

    asyncio.run(scenario())

@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("stage", ["review", "inference"])
@pytest.mark.parametrize("endpoint", ["vad", "final"])
def test_stream_endpoint_rearms_local_interruption_before_local_silence(transport, stage, endpoint):
    """A recognizer can conclude a phrase before the local energy gate resets."""
    async def scenario():
        async with hud(transport) as test:
            test.model.hold = True
            await start_speech(test)
            await asyncio.wait_for(test.speech.media.wait(), 3)
            await test.page.evaluate("rig.feed(0.4, 8); rig.feed(0, 10)")  # 427 ms < the local 550 ms
            instruction = ("In the current Notepad document, type North Star." if stage == "review"
                           else "type: earlier proposal")
            if endpoint == "vad":
                await test.speech.finish(instruction)
            else:
                await test.speech.peer.send_json({"type": "final", "text": instruction})
            if stage == "review":
                await test.review.wait_for(timeout=3500)
            else:
                await asyncio.wait_for(test.model.inference.wait(), 4)
            await test.page.evaluate("rig.feed(0.4, 2)")
            assert test.engine.active and await test.page.evaluate("rig.sent") == ["task"]
            await test.page.evaluate("rig.feed(0.4, 1)")
            try:
                await test.page.wait_for_function("rig.events.includes('session_end')", timeout=2000)
                assert test.engine.stop_reason == "speech_onset"
                await test.speech.finish("new instruction to review")
                await test.page.wait_for_function("document.querySelector('.pill-input').value === 'new instruction to review'",
                                                  timeout=3000)
                assert not test.desktop.notes_text and not await test.page.evaluate("rig.actions.length")
                assert await test.page.evaluate("rig.sent") == ["task", "speech_interrupt"]
                assert test.model.late == int(stage == "inference")
            finally:
                if test.engine.active:
                    await test.page.evaluate("rig.disconnect()")

    asyncio.run(scenario())

@pytest.mark.parametrize("route", ["direct", "gateway"])
def test_real_pipeline_onset_distinguishes_missed_speech_and_negative_controls(route):
    import math
    import struct

    from benchmarks.hud_onset import measure

    # The lowest gain is intentionally below the energy threshold.
    pcm = b"".join(struct.pack("<h", round(6200 * math.sin(i * .2))) for i in range(4800))
    group = asyncio.run(measure(route, {"tone": pcm}))
    speech = group["trials"][:3]
    assert [row["detected"] for row in speech] == [True, True, False]
    assert all(row["detection_block"] == 3 for row in speech[:2])
    assert all(row["callback_to_ack_ms"] >= row["send_to_ack_ms"] >= 0 for row in speech[:2])
    assert all(row["pcm_matches"] and not row["extra_input"] for row in group["trials"])
    summary = group["summary"]
    assert summary["missed"] == 1 and not summary["false_interruptions"]
    assert summary["controls"] == 4 and summary["late_proposals"] == 7

@pytest.mark.parametrize("mode", ["whisper", "stream"])
@pytest.mark.parametrize("route", ["direct", "gateway"])
def test_quiet_interruption_can_stop_but_never_open_an_utterance_or_approve(mode, route):
    async def scenario():
        async with hud(route, mode) as test:
            async def feed(script):
                # Keep synthetic bursts below one second of buffered PCM.
                if mode == "stream":
                    await test.page.wait_for_function("!rig.audio.bufferedAmount", timeout=3000)
                    assert await test.page.evaluate("rig.audio.readyState === WebSocket.OPEN")
                await test.page.evaluate(script)

            test.speech.transcript = "check the next draft"
            await start_speech(test)
            await feed("rig.feed(.002, 1, 160); rig.feed(.003, 1, 240); rig.feed(.0018, 1, 200); rig.feed(0, 12)")
            await feed("rig.feed(0, 12)")
            assert not test.engine.active and not await test.page.evaluate("rig.sent.length")
            pending = asyncio.create_task(
                test.engine.run_task("In the current Notepad document, type Blue Bird.", source="voice")
            )
            try:
                await test.review.wait_for(timeout=4000)
                await feed("rig.feed(.007, 12)")
                await feed("rig.feed(0, 14); rig.feed(.006, 1); rig.feed(.012, 1); rig.feed(.007, 1)")
                assert not pending.done() and not await test.page.evaluate("rig.sent.length")
                await feed("rig.feed(0, 14); rig.feed(.002, 1, 160); rig.feed(.003, 1, 240)")
                assert not pending.done() and not await test.page.evaluate("rig.sent.length")
                await feed("rig.feed(.0018, 1, 200); rig.feed(0, 12)")
                await feed("rig.feed(0, 12)")
                result = await asyncio.wait_for(asyncio.shield(pending), timeout=4)
                assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
                assert await test.page.evaluate("rig.sent") == ["speech_interrupt"]
                if mode == "whisper":
                    assert not test.speech.bytes and not test.speech.media.is_set()
                    await test.page.evaluate("rig.feed(.4, 8); rig.feed(0, 24)")
                else:
                    await test.speech.finish(test.speech.transcript)
                await test.page.wait_for_function("text => document.querySelector('.pill-input').value === text",
                                                  arg=test.speech.transcript, timeout=4000)
                assert await test.page.evaluate("rig.sent") == ["speech_interrupt"]
                assert not test.model.tasks and not test.desktop.notes_text
            finally:
                if not pending.done():
                    await test.engine.stop()
                    await pending

    asyncio.run(scenario())
