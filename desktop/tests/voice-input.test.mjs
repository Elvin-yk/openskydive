// Run with node --experimental-strip-types desktop/tests/voice-input.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  CONNECTION_PRESETS, LOCAL_GATEWAY, architectureFor, changeProfile, connectionDraft, connectionFields,
  draftVoice, profileOf, resolveRecordedInput, settingsPatch, voiceInput, voiceRoute,
} from "../src/shared/connection.ts";
import { DaemonClient } from "../src/shared/client.ts";

const gateway = { gateway_profile: "realtime", gateway_url: "http://localhost:9000" };

test("HD pointing is opt-in and follows the direct normalized output selection", () => {
  const draft = { ...connectionDraft(saved), provider: "openai", profile: null, output: "normalized" };
  assert.equal(draft.hdPoints, false);
  const patch = settingsPatch({ ...draft, hdPoints: true }, saved);
  assert.equal(patch.openai_hd_points, true);
  assert.equal(connectionDraft({ ...saved, ...patch }).hdPoints, true);
  assert.equal(settingsPatch({ ...draft, hdPoints: true, output: "pixel" }, saved).openai_hd_points, false);
  assert.ok(!("openai_hd_points" in settingsPatch({ ...draft, hdPoints: true, profile: "step" }, saved)));
});

test("Windows native clicks require an assisted A draft and an explicit opt-in", () => {
  const initial = { ...saved, windows_uia: { status: "idle", count: 0 } };
  const draft = { ...connectionDraft(initial), visionOnly: false, anchor: true, output: "normalized" };
  assert.equal(settingsPatch(draft, initial).windows_uia_actions, false);
  const enabled = { ...draft, nativeControls: true };
  const patch = settingsPatch(enabled, initial);
  assert.equal(patch.windows_uia_actions, true);
  assert.equal(patch.openai_tool_calling, false);
  assert.equal(connectionDraft({ ...initial, ...patch }).output, "normalized");
  for (const edits of [{ visionOnly: true }, { anchor: false }, { policy: "guide" }, { profile: "native-realtime" }]) {
    assert.equal(settingsPatch({ ...enabled, ...edits }, initial).windows_uia_actions, false);
  }
  assert.ok(!("windows_uia_actions" in settingsPatch(enabled, saved)));
});

test("unverified results remain explicit in HUD and narration", () => {
  const timeline = [], speech = [];
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", {
    onTimeline: item => timeline.push(item.text), onSpokenMessage: text => speech.push(text),
  });
  const finish = data => client.handleMessage({ type: "event", event: { type: "done", data } });
  finish({ verification: "unknown", text: "Sent" });
  finish({ verification: "unknown", reason: "preview_only", text: "请核对标注" });
  finish({ verification: "unknown", reason: "entry_checked", text_verification: "matched" });
  finish({ verification: "unknown", reason: "entry_checked", text_verification: "unknown", text: "Sent" });
  assert.deepEqual(timeline, ["结果待核对 · Sent", "请核对标注", "已在光标处核对输入文字，请确认目标文档。", "结果待核对 · Sent"]);
  assert.deepEqual(speech, timeline);
});

test("the daemon and the settings preview agree for current and legacy connections", () => {
  const cases = JSON.parse(readFileSync(new URL("../../tests/connection_cases.json", import.meta.url)));
  for (const [name, input, architecture, , voice] of cases) {
    const settings = { provider: "openai", ...input, has_stt_api_key: !!input.stt_api_key };
    assert.equal(architectureFor(profileOf(settings)), architecture, name);
    assert.equal(voiceRoute(settings), voice, name);
  }
  assert.equal(voiceInput({ ...gateway, connection: { voice: "off" } }), "off");
  assert.equal(resolveRecordedInput({ ...gateway, voice_input: "gateway" }, "off"), "unavailable");
});

const saved = {
  provider: "openai", effective_model: "vl", effective_base_url: "http://localhost:8000/v1",
  stt_base_url: "http://localhost:8178/v1", stt_model: "whisper-1", has_stt_api_key: true,
  policy: "strict", voice_input: "whisper", connection_revision: 7, vision_only: true,
};

test("switching recipes keeps drafts separate and never submits inactive credentials", () => {
  const direct = { ...connectionDraft(saved), apiKey: "direct-key", sttKey: "stt-key" };
  const step = { ...changeProfile(direct, "step"), gateway: { url: "ws://localhost:8701", token: "step-key" } };
  const live = { ...changeProfile(step, "native-realtime"), live: { url: "ws://localhost:8702", token: "live-key" } };
  const b = settingsPatch(live, saved);
  assert.equal(b.connection_revision, 7);
  assert.equal(b.gateway_profile, "native-realtime");
  assert.equal(b.gateway_token, "live-key");
  assert.equal(b.gateway_url, "ws://localhost:8702");
  for (const name of ["api_key", "voice_input", "stt_base_url", "stt_api_key", "stt_model", "local_fast_commands"]) {
    assert.equal(name in b, false, name);
  }
  const back = changeProfile(live, "step");
  assert.equal(draftVoice(back, saved), "whisper");
  const a = settingsPatch({ ...back, voice: "gateway" }, saved);
  assert.equal(a.gateway_token, "step-key");
  assert.equal(a.gateway_url, "ws://localhost:8701");
  assert.equal(a.voice_input, "gateway");
  assert.equal(a.temporal_context, false);
  assert.equal(a.policy, "strict");
  assert.ok(!("api_key" in a || "stt_api_key" in a || "stt_base_url" in a));
  const restored = settingsPatch(changeProfile(back, null), saved);
  assert.equal(restored.api_key, "direct-key");
  assert.equal(restored.stt_api_key, "stt-key");
  assert.equal(restored.gateway_url, "");
  assert.ok(!("gateway_token" in restored));
});

test("both drivers expose the same desktop controls without re-enabling shortcuts in vision-only mode", () => {
  for (const profile of [null, "step", "native-realtime"]) {
    const draft = { ...changeProfile(connectionDraft(saved), profile),
      visionOnly: false, localFast: false, anchor: false, maxSteps: "12", stream: false };
    const patch = settingsPatch(draft, saved);
    assert.equal(patch.max_steps, 12);
    assert.equal(patch.stream_actions, false);
    assert.equal(patch.local_fast_commands, false);
    assert.equal(patch.grounding_anchor, false);
    const pure = settingsPatch({ ...draft, visionOnly: true, localFast: true, anchor: true }, saved);
    assert.ok(!("local_fast_commands" in pure || "grounding_anchor" in pure));
  }
});

test("invalid input combinations cannot be saved or silently changed to shared transcription", () => {
  const direct = connectionDraft(saved);
  assert.throws(() => settingsPatch({ ...direct, sttUrl: " " }, saved), /转写服务/);
  assert.throws(() => settingsPatch({ ...direct, voice: "clip" }, saved), /语音输入/);
  assert.throws(() => settingsPatch({ ...direct, maxSteps: "0" }, saved), /步数/);
  const clip = { ...changeProfile(direct, "step"), voice: "clip" };
  assert.equal(changeProfile(clip, null).voice, "off");
  assert.equal(settingsPatch(clip, saved).voice_input, "clip");
  assert.throws(() => settingsPatch({ ...clip, gateway: { url: " ", token: "" } }, saved), /网关地址/);
});

test("recipes resolve to existing connection fields and round trip without a preset flag", () => {
  const saved = { ...gateway, realtime: true, temporal_context: true, policy: "strict", api_key: "test" };
  const modules = CONNECTION_PRESETS.map(({ profile }) =>
    connectionFields(profile !== null, LOCAL_GATEWAY, profile ?? "auto", saved));
  assert.deepEqual(modules, [
    { gateway_url: "", gateway_profile: "auto", realtime: false, temporal_context: false },
    { gateway_url: LOCAL_GATEWAY, gateway_profile: "step", realtime: false, temporal_context: false },
    { gateway_url: LOCAL_GATEWAY, gateway_profile: "native-realtime", realtime: true, temporal_context: true },
  ]);
  for (const fields of modules) {
    assert.deepEqual(connectionFields(!!fields.gateway_url, fields.gateway_url, fields.gateway_profile, fields), fields);
  }
  assert.deepEqual(modules.map(voiceInput), ["transcribe", "probe", "native"]);
  assert.equal(voiceInput({ ...modules[2], stt_base_url: "http://localhost:8178" }), "native");
  assert.equal(voiceInput({ ...modules[1], stt_base_url: "http://localhost:8178" }), "transcribe");
});

test("HTTP transcription and failed streaming probes never select raw PCM", () => {
  for (const backend of [undefined, "remote:stt", "faster-whisper:small", "unknown"]) {
    assert.equal(resolveRecordedInput(gateway, backend), "transcribe");
  }
  assert.equal(resolveRecordedInput({ ...gateway, stt_base_url: "http://localhost:8178" }, "off"), "transcribe");
  // No URL means no authorized destination for the key. Never reuse a hidden direct endpoint.
  assert.equal(resolveRecordedInput({ ...gateway, has_stt_api_key: true }, "off"), "unavailable");
});

test("a legacy STT probe only allows raw audio on explicit realtime profiles with STT off", () => {
  for (const gateway_profile of ["auto", "step", "balanced"]) {
    assert.equal(resolveRecordedInput({ ...gateway, gateway_profile }, "off"), "unavailable");
  }
  for (const gateway_profile of ["realtime", "local-realtime"]) {
    assert.equal(resolveRecordedInput({ ...gateway, gateway_profile }, "off"), "native");
  }
  assert.equal(resolveRecordedInput(null, "off"), "unavailable");
});

test("the ASR probe chooses at most one pipeline, including a late ready event", () => {
  let socket;
  const original = { window: globalThis.window, WebSocket: globalThis.WebSocket };
  globalThis.window = globalThis;
  globalThis.WebSocket = class {
    constructor(url) { this.url = String(url); socket = this; }
    close() {}
  };
  try {
    const client = new DaemonClient("http://localhost", "ws://localhost/ws", {});
    const choices = [];
    const start = () => client.openStreamingAudio({
      onReady: () => choices.push("stream"),
      onUnavailable: (_, backend) => choices.push(resolveRecordedInput(gateway, backend)),
    });
    const send = (type, backend) => socket.onmessage({ data: JSON.stringify({ type, backend }) });
    start();
    send("unavailable", "off");
    send("ready");
    start();
    send("error", "off");
    start();
    send("ready");
    send("unavailable", "off");
    assert.deepEqual(choices, ["native", "transcribe", "stream"]);
    const handle = client.openStreamingAudio({
      onFinal: text => choices.push(text), onClose: () => choices.push("closed"),
    }, 42);
    assert.equal(new URL(socket.url).searchParams.get("revision"), "42");
    send("ready");
    send("error");
    send("final");
    socket.onclose();
    handle.close();
    assert.deepEqual(choices, ["native", "transcribe", "stream", "closed"]);
  } finally {
    Object.assign(globalThis, original);
  }
});
