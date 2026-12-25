// Run with node --experimental-strip-types desktop/tests/holo4-client.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import {
  CANONICAL_ACTIONS_V3, CONNECTION_PRESETS, HOLO4_MODEL, HOLO4_PROFILE, LOCAL_GATEWAY,
  architectureFor, changeProfile, connectionDraft, connectionFields, draftVoice, holo4CapabilityReport,
  holo4Crosslink, holo4ProbeIdentity, holo4ProbeNotice, isHolo4Profile, settingsPatch, voiceChoices, voiceInput,
  voiceRoute,
} from "../src/shared/connection.ts";
import {
  DaemonClient, formatConfidence, plannerSummary, validActionCount, validConfidence,
} from "../src/shared/client.ts";

const saved = {
  provider: "openai", effective_model: "vl", effective_base_url: "http://localhost:8000/v1",
  stt_base_url: "", stt_model: "whisper-1", has_stt_api_key: false, policy: "balanced",
  voice_input: "auto", connection_revision: 3, vision_only: true,
};

const model = {
  id: "Holo4-35B-A3B", name: "Holo4-35B-A3B",
  repository: "Hcompany/Holo4-35B-A3B", base_model: "Qwen/Qwen3.6-35B-A3B", license: "Apache-2.0",
  visual_budget: { name: "720p", max_width: 1280, max_pixels: 921600 },
  output: {
    default_format: "compact", formats: ["json", "compact", "action_tokens"],
    max_actions: 3, confidence_metadata: true, confidence_head: false,
  },
  features: {
    vision: true, live_vision: true, streaming_actions: false, temporal_frames: 1,
    audio: false, incremental_audio: false, audio_crosslink: false,
    mtp: false, mtp_layers: 0, confidence_metadata: true, confidence_head: false,
  },
};

const backendCaps = {
  coordinate_space: "norm1000", action_schema: "openskydive.actions.v3",
  actions: [...CANONICAL_ACTIONS_V3], max_actions: 3, confidence: true,
  mtp: false, mtp_layers: 0, modes: ["step", "realtime"], temporal_frames: 1,
  streaming_actions: false, max_frame_width: 1280, audio: false, incremental_audio: false,
};

const probe = {
  ok: true, latency_ms: 12, gateway_url: LOCAL_GATEWAY, modes: ["step"],
  capabilities: backendCaps, route: HOLO4_PROFILE,
  model, readiness: { state: "ready", checked: true, detail: "Served model is listed by /v1/models." },
  adapters: [{ route: HOLO4_PROFILE, model, readiness: { state: "ready", checked: true } }],
};

test("Holo4 is an explicit A-step gateway preset that composes existing fields", () => {
  const preset = CONNECTION_PRESETS.find(item => item.profile === HOLO4_PROFILE);
  assert.deepEqual(preset, { name: "Holo4 gateway", architecture: "A", profile: HOLO4_PROFILE });
  assert.equal(isHolo4Profile(HOLO4_PROFILE), true);
  assert.equal(isHolo4Profile("step"), false);
  assert.equal(architectureFor(HOLO4_PROFILE), "A");
  assert.equal(HOLO4_MODEL, "Hcompany/Holo4-35B-A3B");

  const fields = connectionFields(true, LOCAL_GATEWAY, HOLO4_PROFILE, {
    gateway_profile: "holo4", realtime: true, temporal_context: true,
  });
  assert.deepEqual(fields, {
    gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, realtime: false, temporal_context: false,
  });
  assert.deepEqual(connectionFields(true, LOCAL_GATEWAY, fields.gateway_profile, fields), fields);
  assert.equal(voiceInput(fields), "probe");
});

test("Holo4 draft saves frame width and explicit external STT fallback without preset names", () => {
  const prior = {
    ...saved, gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, gateway_frame_width: 1280,
    connection: { architecture: "A", transport: "gateway", mode: "step", voice: "gateway", problem: "" },
  };
  const draft = connectionDraft(prior);
  assert.equal(draft.frameWidth, "1280");
  const patch = settingsPatch(draft, prior);
  assert.equal(patch.gateway_profile, HOLO4_PROFILE);
  assert.equal(patch.gateway_url, LOCAL_GATEWAY);
  assert.equal(patch.gateway_frame_width, 1280);
  assert.equal(patch.realtime, false);
  assert.equal(patch.temporal_context, false);
  assert.equal(patch.voice_input, "auto");
  assert.ok(!("architecture" in patch || "preset" in patch || "connection" in patch));

  const reloaded = connectionDraft({ ...prior, ...patch });
  assert.equal(reloaded.frameWidth, "1280");
  assert.equal(reloaded.profile, HOLO4_PROFILE);

  // 720p/1080p/auto only; fail closed on an unknown width.
  for (const width of ["0", "1280", "1920"]) {
    assert.equal(settingsPatch({ ...draft, frameWidth: width }, prior).gateway_frame_width, Number(width));
  }
  assert.throws(() => settingsPatch({ ...draft, frameWidth: "1024" }, prior), /Screen width/);
  // Leaving Holo4 resets the request to auto; existing step/continuous fields stay untouched.
  const step = settingsPatch(changeProfile(draft, "step"), prior);
  assert.equal(step.gateway_frame_width, 0);
  assert.equal(step.gateway_profile, "step");
});

test("Holo4 CrossLink/native audio is capability gated and fails closed after a probe", () => {
  assert.equal(holo4Crosslink(), false);
  assert.equal(holo4Crosslink({ audio: true }), false);
  assert.equal(holo4Crosslink({ audio: true, incremental_audio: true }), true);
  assert.equal(holo4Crosslink({ crosslink: true }), true);
  assert.equal(holo4Crosslink({ native_audio: true }), true);
  assert.equal(holo4Crosslink({}, { features: { audio_crosslink: true } }), true);
  assert.equal(holo4Crosslink({}, model), false);

  assert.deepEqual(voiceChoices(HOLO4_PROFILE), ["off", "gateway", "stream", "whisper"]);
  assert.deepEqual(voiceChoices(HOLO4_PROFILE, undefined, { audio: true }), ["off", "gateway", "stream", "whisper"]);
  assert.deepEqual(
    voiceChoices(HOLO4_PROFILE, undefined, { crosslink: true }),
    ["off", "native", "gateway", "stream", "whisper"],
  );

  assert.equal(voiceRoute({ gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE }), "gateway");
  assert.equal(voiceRoute({
    gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, stt_base_url: "http://localhost:8178/v1",
  }), "whisper");
  assert.equal(voiceRoute({
    gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, voice_input: "stream",
    stt_base_url: "http://localhost:17881",
  }), "stream");
  // Explicit native is a CrossLink request; the gateway still has to negotiate it.
  assert.equal(voiceRoute({ gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, voice_input: "native" }), "native");

  const prior = {
    ...saved, gateway_url: LOCAL_GATEWAY, gateway_profile: HOLO4_PROFILE, voice_input: "native",
  };
  const draft = connectionDraft(prior);
  // Before a probe, a saved explicit choice stays readable; after a negative probe it is unavailable.
  assert.equal(draftVoice(draft, prior), "native");
  assert.equal(draftVoice(draft, prior, {}), "unavailable");
  assert.equal(draftVoice(draft, prior, { audio: true, incremental_audio: true }), "native");
  assert.throws(() => settingsPatch(draft, prior, {}), /voice input/);
  const patch = settingsPatch(draft, prior, { audio: true, incremental_audio: true });
  assert.equal(patch.voice_input, "native");
  // Without a probe result, saving a previously chosen value is still round-trippable.
  assert.equal(settingsPatch(draft, prior).voice_input, "native");
});

test("Holo4 capability report surfaces compact_v2, chunks, confidence and fails closed", () => {
  const report = holo4CapabilityReport(backendCaps, { model, readiness: probe.readiness, frameWidth: "1280" });
  assert.equal(report.ok, true);
  assert.equal(report.actions.length, 40);
  assert.equal(report.maxActions, 3);
  assert.equal(report.confidence, true);
  assert.equal(report.confidenceHead, false);
  assert.equal(report.mtp, false);
  assert.equal(report.mtpLayers, 0);
  assert.equal(report.format, "compact");
  assert.deepEqual(report.formats, ["json", "compact", "action_tokens"]);
  assert.equal(report.thought, true);
  assert.equal(report.maxFrameWidth, 1280);
  assert.equal(report.effectiveWidth, 1280);
  assert.equal(report.crosslink, false);
  assert.equal(report.visualBudget.max_pixels, 921600);
  assert.ok(report.notes.some(note => /CrossLink/.test(note) && /external STT/.test(note)));
  assert.ok(report.notes.some(note => /MTP/.test(note)));

  // Only negotiated actions are listed; unknown names are dropped, never advertised.
  const subset = holo4CapabilityReport({
    ...backendCaps, actions: ["click", "key", "teleport", "done"], max_actions: 1, confidence: false, mtp: true, mtp_layers: 2,
  }, { frameWidth: "0" });
  assert.equal(subset.ok, true);
  assert.deepEqual(subset.actions, ["click", "key", "done"]);
  assert.deepEqual(subset.ignoredActions, ["teleport"]);
  assert.equal(subset.maxActions, 1);
  assert.equal(subset.confidence, false);
  assert.equal(subset.mtp, true);
  assert.equal(subset.mtpLayers, 2);
  assert.ok(subset.notes.some(note => /below the 3-action window/.test(note)));

  // Missing actions or max_actions is fail-closed.
  const noActions = holo4CapabilityReport({ ...backendCaps, actions: [] }, { frameWidth: "0" });
  assert.equal(noActions.ok, false);
  assert.match(noActions.problems.join(" "), /canonical actions/);
  const noMax = holo4CapabilityReport({ ...backendCaps, max_actions: undefined }, { frameWidth: "0" });
  assert.equal(noMax.ok, false);
  assert.match(noMax.problems.join(" "), /max_actions/);
  const noCaps = holo4CapabilityReport(undefined, { frameWidth: "0" });
  assert.equal(noCaps.ok, false);
  assert.equal(noCaps.actions.length, 0);

  // 1080p requires an advertised >= 1920 width; 720p/default does not.
  const hd = holo4CapabilityReport(backendCaps, { model, frameWidth: "1920" });
  assert.equal(hd.ok, false);
  assert.equal(hd.effectiveWidth, 1280);
  assert.match(hd.problems.join(" "), /1080p/);
  const hdSupported = holo4CapabilityReport({
    ...backendCaps, max_frame_width: 1920,
  }, { model: { ...model, visual_budget: { ...model.visual_budget, name: "1080p", max_width: 1920, max_pixels: 2073600 } }, frameWidth: "1920" });
  assert.equal(hdSupported.ok, true);
  assert.equal(hdSupported.effectiveWidth, 1920);
  assert.equal(hdSupported.requestedWidth, 1920);

  // Native voice with no advertised CrossLink capability fails closed.
  const native = holo4CapabilityReport(backendCaps, { model, frameWidth: "0", voice: "native" });
  assert.equal(native.ok, false);
  assert.match(native.problems.join(" "), /CrossLink/);
  const crosslinked = holo4CapabilityReport({ ...backendCaps, crosslink: true }, { model, frameWidth: "0", voice: "native" });
  assert.equal(crosslinked.ok, true);
  assert.equal(crosslinked.crosslink, true);

  // Model readiness is surfaced; unavailable fails closed.
  const unavailable = holo4CapabilityReport(backendCaps, {
    model, frameWidth: "0", readiness: { state: "unavailable", detail: "Served model missing" },
  });
  assert.equal(unavailable.ok, false);
  assert.match(unavailable.problems.join(" "), /unavailable/);
});

test("Holo4 probe notice reports negotiated identity and fails closed on missing capabilities", () => {
  const identity = holo4ProbeIdentity(probe);
  assert.equal(identity.model.repository, "Hcompany/Holo4-35B-A3B");
  assert.equal(identity.readiness.state, "ready");

  const notice = holo4ProbeNotice(probe, { frameWidth: "1280", voice: "auto" });
  assert.equal(notice.ok, true);
  assert.match(notice.text, /40 canonical actions/);
  assert.match(notice.text, /up to 3 actions per chunk/);
  assert.match(notice.text, /confidence metadata declared/);
  assert.match(notice.text, /CrossLink not declared, using external STT/);
  assert.match(notice.text, /readiness ready/);
  assert.match(notice.text, /No screen, task or audio was sent/);

  const missing = holo4ProbeNotice({ ...probe, capabilities: undefined }, { frameWidth: "1280", voice: "auto" });
  assert.equal(missing.ok, false);
  const hd = holo4ProbeNotice({ ...probe, capabilities: { ...backendCaps, max_frame_width: 1280 } },
    { frameWidth: "1920", voice: "auto" });
  assert.equal(hd.ok, false);
  assert.match(hd.text, /1080p/);
});

test("protocol v2 confidence and action chunks are validated and displayed", () => {
  assert.equal(validConfidence(0), 0);
  assert.equal(validConfidence(100), 100);
  assert.equal(validConfidence(82.4), 82.4);
  for (const bad of [-1, 100.1, Number.NaN, Infinity, "80", true, null, undefined]) {
    assert.equal(validConfidence(bad), null, String(bad));
  }
  assert.equal(validActionCount(1), 1);
  assert.equal(validActionCount(3), 3);
  assert.equal(validActionCount(8), 8);
  for (const bad of [0, 9, 1.5, "3", true, null]) assert.equal(validActionCount(bad), null);
  assert.equal(formatConfidence(82.4), "82.4");
  assert.equal(formatConfidence(88), "88");

  assert.match(plannerSummary("step", "click", 82.4, 3), /3 actions.*confidence 82\.4.*[Cc]hecked/);
  assert.match(plannerSummary("step", "click", 88, 1), /1 actions.*confidence 88/);
  // Invalid metadata is dropped rather than displayed.
  assert.equal(plannerSummary("step", "click", 120, 9), "Step gateway returned click. Checked on this computer before it runs");
});

test("DaemonClient surfaces v2 confidence, chunks, thoughts and gateway model identity", () => {
  const timeline = [], patches = [];
  const client = new DaemonClient("http://localhost", "ws://localhost/ws", {
    onTimeline: item => timeline.push(item),
    onStatusPatch: patch => patches.push(patch),
    onOverlay: () => {},
  });
  const emit = (type, data) => client.handleMessage({ type: "event", event: { type, data } });

  emit("model_proposal", { planner: "step", kind: "click", confidence: 82.4, response_action_count: 3 });
  assert.match(timeline.at(-1).text, /Step gateway returned click \(3 actions · confidence 82\.4\)/);
  assert.deepEqual(patches.at(-1), {
    planner: "step", first_proposal: "click", first_confidence: 82.4, first_action_count: 3,
  });

  emit("confidence_decision", { raw: 82.4, n_actions: 3, route: "L1" });
  assert.deepEqual(patches.at(-1), { confidence_decision: { raw: 82.4, n_actions: 3, route: "L1" } });

  emit("thought", { step: 1, text: "open notes then click" });
  assert.equal(timeline.at(-1).kind, "thought");
  assert.equal(timeline.at(-1).text, "open notes then click");

  emit("action", {
    step: 1, describe: "Click Notes", action: { type: "click" }, ok: true,
    confidence: 88, index: 0, response_action_count: 3,
  });
  const chunk = timeline.at(-1);
  assert.equal(chunk.kind, "action");
  assert.match(chunk.text, /Action 1\/3 · confidence 88/);
  assert.equal(chunk.confidence, 88);
  assert.equal(chunk.chunkIndex, 0);
  assert.equal(chunk.chunkCount, 3);

  // Invalid confidence/chunk metadata is not rendered.
  emit("action", { step: 2, describe: "Click Done", action: { type: "click" }, ok: true, confidence: 101, index: 0, response_action_count: 9 });
  assert.equal(timeline.at(-1).text, "Click Done");
  assert.equal(timeline.at(-1).confidence, undefined);

  emit("gateway_session", {
    route: "holo4", capabilities: backendCaps, model, readiness: probe.readiness,
  });
  assert.deepEqual(patches.at(-1), {
    route: "holo4", gateway_capabilities: backendCaps, gateway_model: model, gateway_readiness: probe.readiness,
  });
  emit("task", {});
  assert.deepEqual(patches.at(-1), {
    planner: "", first_proposal: "", first_confidence: null, first_action_count: null,
  });
});
