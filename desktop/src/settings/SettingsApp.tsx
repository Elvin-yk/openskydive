import React, { useEffect, useRef, useState } from "react";
import { LANGUAGES, sentences, t } from "../shared/i18n";
import { HoloPanel } from "./HoloPanel";
import { Holo4Panel } from "./Holo4Panel";
import { Qwen4Panel } from "./Qwen4Panel";
import { LocalAsrPanel } from "./LocalAsrPanel";
import { FlashDiagnostics } from "./FlashDiagnostics";
import { SettingsImport } from "./SettingsImport";
import { daemonHeaders } from "../shared/client";
import {
  activeGateway, API_SERVICES, applyUiMode, architectureFor, canShareControls, changeProfile, connectionDraft,
  draftVoice, editConnection, hasAdvancedConfig, holo4ProbeNotice, HOLO4_PROFILE, isQwen4Profile, isVisualGatewayProfile,
  localAKindOf, localAsrError, localAsrFields, QWEN4_PROFILE, qwen4ProbeNotice, settingsPatch, speechEndpoint, uiModeOf, usesLocalAsr,
  type ConnectionDraft, type UiMode,
} from "../shared/connection";
import { Orb } from "../shared/Orb";
import type { ClientSettings, GatewayTestResult } from "../shared/types";
import {
  ApiAdvancedFields, ApiFields, CompactDestinations, Destinations, GatewayFields, LocalAFields, LogLink,
  SimpleLocalFields, SimpleVoiceToggle, Toggle, useApiCheck, VoiceFields, type Editor, type Protocols,
} from "./ConnectionForm";

const DEFAULT_HTTP = "http://127.0.0.1:9998";
const routes = ["step", "auto", "realtime", "local-realtime", "low-latency", "balanced", "high-accuracy"];

function WindowsControls({ saved, draft: d, update }: Editor) {
  const uia = saved.windows_uia;
  if (!uia) return null;
  if (uia.status === "unavailable") {
    return <p>{t("The Windows control interface is unavailable. Install comtypes in the client's Python environment and restart.")}</p>;
  }
  const supported = d.profile === null ? d.provider !== "mock"
    : d.profile === "step" || d.profile === "continuous" || isVisualGatewayProfile(d.profile) ||
      (d.profile === saved.gateway_profile && saved.connection?.mode === "step");
  return <>
    {typeof saved.share_controls === "boolean" && (canShareControls(d, saved) ? <>
      <Toggle label={t("Share control summaries with the action model")} checked={d.shareControls}
        change={shareControls => update({ shareControls })} />
      <p>{t("Each action request can include the type, name and center of up to 48 controls in the front window along with the screenshot. Names can contain private information. You need to turn this on again after switching connections.")}</p>
    </> : supported ? <p>{t("Save the new connection first, then turn on control summary sharing for it.")}</p>
      : <p>{t("Control summary sharing works with direct API, step gateway and continuous streaming.")}</p>)}
    {(d.anchor || d.shareControls) && <p>{sentences(uia.status === "idle" ? t("The next turn will read controls in the front window.") :
      t("The last read found {count} controls ({status}).", { count: uia.count, status: uia.status }), t("The full control tree and typed values stay on this computer."))}</p>}
    {d.anchor && (d.profile === null || d.profile === "step" || d.profile === "continuous" || isVisualGatewayProfile(d.profile)) &&
      (d.profile === "continuous" ? <p>{t("Continuous streaming clicks with the mouse. To click through controls, choose turn-based inference.")}</p>
      : d.policy === "guide" ? <p>{t("Guide only marks positions. To set up control clicks, choose a policy that allows actions first.")}</p>
      : <>
        <p>{t("Editor focus is checked for each entry. Supported controls can verify newly typed text on this computer. Turn off control assistance to stop this.")}</p>
      </>)}
  </>;
}

function PolicyField({ draft: d, update }: Editor) {
  return (
    <>
      <label className="field">
        {t("What it is allowed to do")}
        <select value={d.policy} onChange={e => update({ policy: e.target.value as ClientSettings["policy"] })}>
          <option value="guide">{t("Just point things out (I click myself)")}</option>
          <option value="strict">{t("Ask before most actions")}</option>
          <option value="balanced">{t("Work automatically, ask before sensitive steps (Recommended)")}</option>
          <option value="permissive">{t("Work automatically, block only high-risk actions")}</option>
          <option value="off">{t("Turn off all safeguards · Unsafe")}</option>
        </select>
      </label>
      {d.policy === "off" && <p className="safety-warning" role="alert">
        <strong>{t("Warning: unsafe mode.")}</strong>{t("This turns off confirmations and blocking (including destructive commands), second-model review, pausing when you move the mouse, window focus protection and loop protection. The agent acts on the desktop directly and can cause permanent data loss or leak sensitive information. Use it only in a controlled environment you are authorized to use. The other policies keep the default safeguards.")}
      </p>}
    </>
  );
}

function ExecutionFields({ saved, draft: d, update }: Editor) {
  const speechText = d.profile === "continuous" && ["stream", "gateway"].includes(draftVoice(d, saved));
  const shortcutLabel = architectureFor(d.profile) === "A" ? t("L0 local shortcuts")
    : speechText ? t("L0 local shortcuts · Keyboard and final transcripts") : t("L0 local shortcuts · Keyboard only");
  return (
    <section>
      <h3>{t("Observe and act")}</h3>
      <Toggle label={t("Vision only, using just the screen")} checked={d.visionOnly} change={visionOnly => update({ visionOnly })} />
      {d.visionOnly ? <p>{t("Vision only turns off L0 shortcuts and control assistance. Turn off “Vision only” to set them separately.")}</p> : <>
        <Toggle label={t("Use controls on this computer to locate and verify")} checked={d.anchor} change={anchor => update({ anchor })} />
        <WindowsControls saved={saved} draft={d} update={update} />
        <Toggle label={shortcutLabel} checked={d.localFast} change={localFast => update({ localFast })} />
        <p>{d.policy === "off"
          ? t("Saying just “Open browser” can use L0. Naming a taskbar icon or asking for a search goes to the model. Safeguards are off, so shortcuts skip safety confirmation.")
          : t("Saying just “Open browser” can use L0. Naming a taskbar icon or asking for a search goes to the model. Shortcuts go through the same safety checks.")}</p>
      </>}
      {d.profile === "continuous" && <>
        <Toggle label={t("Include the previous screen in each request")} checked={d.previousFrame} change={previousFrame => update({ previousFrame })} />
        <p>{t("When off, streaming continues and each turn uses only the current screen. Including the previous screen needs model support and can add delay.")}</p>
      </>}
      <Toggle label={t("Pause when I move the mouse")} checked={d.takeover} change={takeover => update({ takeover })} />
      <Toggle label={t("Mark action positions automatically")} checked={d.overlay} change={overlay => update({ overlay })} />
      <label className="field">
        {t("Maximum steps per task")}
        <input type="number" min="1" max="200" value={d.maxSteps} onChange={e => update({ maxSteps: e.target.value })} />
      </label>
      <Toggle label={t("Parse complete actions while streaming")} checked={d.stream} change={stream => update({ stream })} />
      <Toggle label={t("Protect the focus of the front window")} checked={d.focus} change={focus => update({ focus })} />
      {d.focus && <label className="field">
        {t("Extra protected window keywords")}
        <input value={d.protectedWindows} placeholder={t("Separate with commas")}
          onChange={e => update({ protectedWindows: e.target.value })} />
      </label>}
      <Toggle label={t("Record actions and screenshots on this computer")} checked={d.record} change={record => update({ record })} />
      <p>{t("Recording starts with the next task. Turning this off and saving stops the current recording. Saved recordings stay on this computer.")}</p>
      {d.record && <p>{t("Recordings contain task text, screenshots and actions, and may include sensitive information. Don't share them as they are.")}</p>}
    </section>
  );
}

type Notice = { ok: boolean; text: string };

function SettingsEditor({ http, token, initial, protocols, mac }: {
  http: string; token: string; initial: ClientSettings; protocols: Protocols; mac: boolean;
}) {
  const [saved, setSaved] = useState(initial);
  const [draft, setDraft] = useState(() => connectionDraft(initial));
  const lastCloud = useRef<ConnectionDraft | null>(uiModeOf(draft) === "cloud_a" ? draft : null);
  const lastLocalA = useRef<ConnectionDraft | null>(uiModeOf(draft) === "local_a" ? draft : null);
  const lastLocalKind = useRef<"local_b" | "ollama">(
    uiModeOf(draft) === "local_a" && localAKindOf(draft) === "ollama" ? "ollama" : "local_b",
  );
  const [advancedOpen, setAdvancedOpen] = useState(() => hasAdvancedConfig(draft, initial));
  const [busy, setBusy] = useState<"test" | "voice" | "save" | null>(null);
  const [probeResult, setTest] = useState<Notice | null>(null);
  const [gatewayTest, setGatewayTest] = useState<GatewayTestResult | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [dirty, setDirty] = useState(false);
  const mode = uiModeOf(draft);
  const live = architectureFor(draft.profile) === "B";
  const direct = draft.profile === null;
  const legacy = !live && !direct && draft.profile !== "step" && !isVisualGatewayProfile(draft.profile);
  const probeCaps = gatewayTest ? (gatewayTest.capabilities ?? {}) : undefined;
  const voice = draftVoice(draft, saved, probeCaps);
  const [speechTest, setSpeechTest] = useState<Notice | null>(null);

  function clearTest() {
    setTest(null);
    setGatewayTest(null);
    setSpeechTest(null);
  }

  function update(fields: Partial<ConnectionDraft>) {
    if ("voice" in fields || "sttKey" in fields || "sttUrl" in fields) {
      setSpeechTest(null);
      if (live || isVisualGatewayProfile(draft.profile)) setTest(null);
    }
    if ("provider" in fields || "baseUrl" in fields || "apiKey" in fields || "gateway" in fields
        || "live" in fields || "frameWidth" in fields) {
      clearTest();
    }
    setDirty(true);
    setNotice(null);
    setDraft(d => editConnection(d, fields, saved));
  }

  function rememberCurrentMode() {
    if (mode === "cloud_a") lastCloud.current = draft;
    else if (mode === "local_a") lastLocalA.current = draft;
  }

  function chooseMode(nextMode: UiMode) {
    if (nextMode === mode) return;
    rememberCurrentMode();
    if (nextMode === "local_b") lastLocalKind.current = "local_b";
    else if (nextMode === "local_a") lastLocalKind.current = "ollama";
    const nextDraft = applyUiMode(draft, nextMode, saved, {
      ...(lastCloud.current ? { cloud_a: lastCloud.current } : {}),
      ...(lastLocalA.current ? { local_a: lastLocalA.current } : {}),
    });
    clearTest();
    setDirty(true);
    setNotice(null);
    setDraft(nextDraft);
  }

  function chooseOllama() {
    rememberCurrentMode();
    lastLocalKind.current = "ollama";
    const ollama = API_SERVICES.find(item => item.id === "ollama")!;
    const changed = changeProfile(draft, null);
    const voicePatch = draft.voice === "off" || draft.voice === "whisper" || draft.voice === "stream"
      ? {} : localAsrFields();
    update({
      profile: changed.profile,
      shareControls: changed.shareControls,
      live: changed.live,
      provider: ollama.provider,
      baseUrl: ollama.url,
      model: ollama.models[0],
      output: "tools",
      apiKey: "",
      tier: "L3",
      ...voicePatch,
    });
  }

  function chooseLocalTab() {
    if (mode !== "cloud_a") return;
    if (lastLocalKind.current === "ollama") chooseOllama();
    else chooseMode("local_b");
  }

  function choose(profile: string | null) {
    if (draft.profile === profile) return;
    rememberCurrentMode();
    update(changeProfile(draft, profile));
  }

  function chooseDirectPreset(provider: "codex" | "mock") {
    rememberCurrentMode();
    const changed = changeProfile(draft, null);
    update({
      profile: changed.profile,
      shareControls: changed.shareControls,
      live: changed.live,
      provider,
      apiKey: "",
      baseUrl: "",
      model: "",
      output: "tools",
      codexFast: false,
      voice: draft.voice === "shared" ? "off" : draft.voice,
      tier: "L3",
    });
  }

  function reset(s: ClientSettings) {
    setSaved(s);
    const next = connectionDraft(s);
    setDraft(next);
    lastCloud.current = uiModeOf(next) === "cloud_a" ? next : null;
    lastLocalA.current = uiModeOf(next) === "local_a" ? next : null;
    lastLocalKind.current = uiModeOf(next) === "local_a" && localAKindOf(next) === "ollama" ? "ollama" : "local_b";
    setDirty(false);
    setNotice(null);
    clearTest();
  }

  const editor: Editor = { saved, draft, update };
  const api = useApiCheck(http, draft, saved, update, token);
  const test = direct ? api.notice : probeResult;

  async function probeSpeech() {
    if (busy) return;
    const gw = activeGateway(draft);
    const independent = voice === "stream";
    if (!(independent ? draft.sttUrl : gw.url).trim()) {
      setSpeechTest({ ok: false, text: t("Enter the service address first.") });
      return;
    }
    setBusy("voice");
    setSpeechTest(null);
    try {
      const destination = independent
        ? speechEndpoint(draft, saved)
        : { gateway_url: gw.url.trim(), gateway_token: gw.token.trim() || undefined };
      const res = await fetch(`${http}/api/audio/stream/test`, {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }),
        body: JSON.stringify({ voice_input: voice, ...destination }),
      });
      const result = await res.json();
      if (!res.ok || !result.ok) {
        throw new Error(result.reason ? localAsrError(result.reason) : result.error || t("Streaming transcription is unavailable."));
      }
      const temporary = usesLocalAsr(draft, saved) && !saved.local_asr?.enabled;
      setSpeechTest({ ok: true, text: sentences(`${result.backend} · ${temporary ? t("Temporary test passed. It takes effect after you save.") : t("Transcription test passed.")}`, t("No audio was sent.")) });
    } catch (error) {
      setSpeechTest({ ok: false, text: error instanceof Error ? error.message : t("Connection failed.") });
    } finally {
      setBusy(null);
    }
  }

  async function probe() {
    if (busy) return;
    if (direct) {
      setBusy("test");
      await api.run();
      setBusy(null);
      return;
    }
    const gw = activeGateway(draft);
    if (!gw.url.trim()) {
      setTest({ ok: false, text: t("Enter the service address first.") });
      return;
    }
    setBusy("test");
    clearTest();
    try {
      const res = await fetch(`${http}/api/gateway/test`, {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          gateway_url: gw.url.trim(), gateway_token: gw.token.trim() || undefined,
          gateway_profile: draft.profile, voice_input: voice,
          ...(isVisualGatewayProfile(draft.profile) && { probe_session: true }),
        }),
      });
      const result = await res.json() as GatewayTestResult;
      if ("modes" in result && isVisualGatewayProfile(draft.profile)) setGatewayTest(result);
      if (!res.ok || !result.ok) throw new Error(result.error || t("Service unavailable. Check the address and key."));
      if (isVisualGatewayProfile(draft.profile)) {
        const check = isQwen4Profile(draft.profile) ? qwen4ProbeNotice(result, draft) : holo4ProbeNotice(result, draft);
        if (!check.ok) throw new Error(check.text);
        setTest({ ok: true, text: check.text });
        return;
      }
      const required = live ? "realtime" : "step";
      if (!legacy && result.modes?.length && !result.modes.includes(required)) {
        throw new Error(t("The gateway is connected but doesn't declare {required} mode.", { required }));
      }
      if (draft.profile === "continuous") {
        if (result.capabilities?.continuous !== "continuous.v1" || !result.capabilities.live_vision ||
            (voice === "native" && !result.capabilities.incremental_audio)) {
          throw new Error(t("The gateway didn't confirm continuous video or the selected audio. Check the service version and model."));
        }
        setTest({ ok: true, text: voice === "native" ? t("Continuous video and native voice negotiated · {latency_ms} ms. No video or speech was sent.", { latency_ms: result.latency_ms })
          : t("Continuous video negotiated · {latency_ms} ms. No video or speech was sent.", { latency_ms: result.latency_ms }) });
      } else {
        setTest({ ok: true, text: t("Connected · {latency_ms} ms. Model capability still needs to be verified.", { latency_ms: result.latency_ms }) });
      }
    } catch (err) {
      setTest({ ok: false, text: err instanceof Error ? err.message : t("Connection failed.") });
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    if (busy) return;
    setBusy("save");
    setNotice(null);
    try {
      const patch = settingsPatch(draft, saved, probeCaps);
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT", headers: daemonHeaders(token, { "Content-Type": "application/json" }), body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || t("Couldn't save."));
      reset(data);
      setNotice({ ok: true, text: data.persist_settings === false ? t("Applied for this run only") : t("Settings saved and applied") });
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : t("Can't reach the local service.") });
    } finally {
      setBusy(null);
    }
  }

  const mod = mac ? "⌘" : "Ctrl";
  return (
    <>
      <main className="content">
        <fieldset disabled={!!busy}>
          <div className="settings-stack">
            <section className="card">
              <div className="row card-head">
                <h2>{t("AI model")}</h2>
                {mode === "local_a" && legacy && <span className="badge">{t("Compatible · {profile}", { profile: draft.profile })}</span>}
                {mode === "local_b" && draft.profile === "native-realtime" && <span className="badge">{t("Realtime compatible")}</span>}
              </div>
              <div className="segments" role="group" aria-label={t("Connection mode")}>
                <button type="button" aria-pressed={mode === "cloud_a"} onClick={() => chooseMode("cloud_a")}>{t("Cloud service (Recommended)")}</button>
                <button type="button" aria-pressed={mode !== "cloud_a"} onClick={chooseLocalTab}>{t("Run on this computer")}</button>
              </div>
              {mode === "cloud_a" ? (
                <ApiFields {...editor} cloudOnly minimal protocols={protocols} models={api.models} />
              ) : (
                <SimpleLocalFields {...editor} mode={mode} onChooseFullDuplex={() => chooseMode("local_b")}
                  onChooseOllama={chooseOllama} models={api.models} />
              )}
              {(!direct || (draft.provider && !["mock", "codex"].includes(draft.provider))) && (
                <div className="test">
                  <button type="button" className="btn" onClick={probe}>
                    {busy === "test" ? t("Checking…") : t("Check connection")}
                  </button>
                  {test && <p role="status" className={test.ok ? "ok" : "error"}>{test.text}{!test.ok && <>{" "}<LogLink /></>}</p>}
                </div>
              )}
            </section>

            <section className="card">
              <div className="row card-head">
                <h2>{t("Voice")}</h2>
              </div>
              <SimpleVoiceToggle {...editor} mode={mode} capabilities={probeCaps} />
              {mode !== "local_b" && usesLocalAsr(draft, saved) && <LocalAsrPanel plain key={saved.connection_revision}
                http={http} token={token} saved={saved} onDownload={() => setSpeechTest(null)} />}
            </section>

            <section className="card">
              <div className="row card-head">
                <h2>{t("Permissions")}</h2>
              </div>
              <PolicyField {...editor} />
              <Toggle label={t("Pause immediately when I move the mouse")} checked={draft.takeover} change={takeover => update({ takeover })} />
            </section>

            <section className="card">
              <div className="row card-head">
                <h2>{t("Keyboard shortcuts")}</h2>
                <span className="muted-tag">{t("Read-only")}</span>
              </div>
              <dl className="shortcuts-list">
                <div><dt>{t("Open or close input box")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>{t("Space")}</kbd></dd></div>
                <div><dt>{t("Start or stop speaking")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>V</kbd></dd></div>
                <div><dt>{t("Stop immediately")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>X</kbd></dd></div>
                <div><dt>{t("Collapse window · Double-press to stop")}</dt><dd><kbd>Esc</kbd></dd></div>
                <div><dt>{t("Allow or deny a confirmation")}</dt><dd><kbd>Y</kbd><span>/</span><kbd>N</kbd></dd></div>
              </dl>
            </section>

            <CompactDestinations {...editor} />

            <details className="advanced-quiet" open={advancedOpen} onToggle={e => setAdvancedOpen(e.currentTarget.open)}>
              <summary>{t("Advanced settings")}</summary>
              <div className="stack">
                <section>
                  <div className="row">
                    <h3>{t("Protocol and developer modes")}</h3>
                    <div className="row-actions">
                      {window.skydiveShell && <button type="button" className="link" onClick={() => window.skydiveShell?.openInspector()}>{t("Web console ↗")}</button>}
                      <SettingsImport http={http} token={token} saved={saved} dirty={dirty} onApplied={next => {
                        reset(next);
                        setNotice({ ok: true, text: t("Connection backed up and imported. Voice is off.") });
                      }} />
                    </div>
                  </div>
                  <div className="shortcuts" role="group" aria-label={t("Developer presets")}>
                    {protocols.codex && <button type="button" aria-pressed={direct && draft.provider === "codex"}
                      onClick={() => chooseDirectPreset("codex")}>{t("Codex CLI · Experimental")}</button>}
                    {protocols.mock && <button type="button" aria-pressed={direct && draft.provider === "mock"}
                      onClick={() => chooseDirectPreset("mock")}>{t("Scripted demo")}</button>}
                    <button type="button" aria-pressed={draft.profile === "step"} onClick={() => choose("step")}>{t("Step gateway")}</button>
                    <button type="button" aria-pressed={draft.profile === QWEN4_PROFILE} onClick={() => choose(QWEN4_PROFILE)}>{t("Qwen4 gateway")}</button>
                    <button type="button" aria-pressed={draft.profile === HOLO4_PROFILE} onClick={() => choose(HOLO4_PROFILE)}>{t("Holo4 gateway")}</button>
                    <button type="button" aria-pressed={draft.profile === "native-realtime"} onClick={() => choose("native-realtime")}>{t("Realtime compatible")}</button>
                  </div>
                  {mode === "local_a" && <LocalAFields {...editor} protocols={protocols} models={api.models} />}
                  {mode === "local_b" && <GatewayFields {...editor} />}
                  {direct && (["openai", "deepseek"].includes(draft.provider) || saved.l2_base_url) && (
                    <ApiAdvancedFields {...editor} />
                  )}
                  {direct && draft.output === "flash" && saved.openai_json_format === "flash" &&
                    !saved.openai_tool_calling && !saved.gateway_url && !dirty &&
                    <FlashDiagnostics http={http} token={token} revision={saved.connection_revision} />}
                  <Qwen4Panel {...editor} probe={gatewayTest} />
                  <Holo4Panel {...editor} probe={gatewayTest} />
                  {!direct && !live && !isVisualGatewayProfile(draft.profile) && <details key={draft.profile} open={legacy}>
                    <summary>{t("Gateway route · {profile}", { profile: draft.profile })}</summary>
                    <label className="field">
                      {t("For existing deployments")}
                      <select value={draft.profile || "auto"} onChange={e => choose(e.target.value)}>
                        {[...new Set([...routes, draft.profile || "auto"])].map(id =>
                          <option key={id} value={id}>{id === "step" ? t("step (turn-based)") : id}</option>)}
                      </select>
                    </label>
                    {legacy && <p>{t("Keeps the older transport behavior. Choose Step gateway to switch to the standard A path.")}</p>}
                  </details>}
                </section>
                <section>
                  <h3>{t("Voice and speech details")}</h3>
                  <VoiceFields {...editor} capabilities={probeCaps} />
                  {(voice === "stream" || voice === "gateway") && (
                    <div className="test">
                      <button type="button" className="btn" onClick={probeSpeech}>
                        {busy === "voice" ? t("Checking…") : t("Test voice")}
                      </button>
                      {speechTest && <p role="status" className={speechTest.ok ? "ok" : "error"}>{speechTest.text}</p>}
                    </div>
                  )}
                </section>
                <Destinations {...editor} compact />
                {saved.holo_supported && !(direct && draft.provider === "codex") &&
                  <HoloPanel key={saved.connection_revision} http={http} token={token} dirty={dirty} {...editor} />}
                <ExecutionFields {...editor} />
              </div>
            </details>
          </div>
        </fieldset>
      </main>
      <footer>
        <span role="status" className={notice ? (notice.ok ? "ok" : "error") : ""}>
          {notice?.text || (dirty ? t("Unsaved changes") : saved.persist_settings === false ? t("Applies to this run only") : t("Keys are saved in the local configuration"))}
        </span>
        {dirty && <button className="btn subtle" type="button" disabled={!!busy} onClick={() => reset(saved)}>{t("Discard changes")}</button>}
        <button className="btn primary" type="button" onClick={save} disabled={!!busy}>
          {busy === "save" ? t("Saving…") : t("Save and apply")}
        </button>
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [shared, setShared] = useState(false);
  const [mac, setMac] = useState(false);
  const [initial, setInitial] = useState<{ http: string; token: string; settings: ClientSettings; protocols: Protocols } | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [restart, setRestart] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function load() {
      try {
        const cfg = await window.skydiveShell?.getConfig();
        if (!signal.aborted) {
          setShared(Boolean(cfg?.shareSettings));
          setMac(cfg?.platform === "darwin");
        }
        const http = (cfg?.daemonHttp || DEFAULT_HTTP).replace(/\/$/, "");
        const token = cfg?.daemonToken || "";
        const [settings, protocols] = await Promise.all(["settings", "providers"].map(async resource => {
          const res = await fetch(`${http}/api/${resource}`, { signal, headers: daemonHeaders(token) });
          if (!res.ok) throw new Error(res.statusText);
          return res.json();
        }));
        if (!signal.aborted) setInitial({ http, token, settings, protocols });
      } catch {
        if (!signal.aborted) setError(true);
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  const setLanguage = window.skydiveShell?.setLanguage;
  return (
    <div className={mac ? "settings-shell mac" : "settings-shell"}>
      <header>
        <span className="orb"><Orb mood="idle" size={18} /></span><strong>{t("Settings")}</strong>
        {shared && <span title={t("Remote control and screen recording can see the settings in this window")}>{t("Visible when sharing")}</span>}
        {setLanguage && <label className="language">{t("Language")}
          <select defaultValue={window.skydiveShell?.languageChoice} onChange={event => {
            void setLanguage(event.target.value).then(setRestart);
          }}>
            <option value="">{t("System language")}</option>
            {Object.entries(LANGUAGES).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
          {restart && <button type="button" className="link" onClick={() => window.skydiveShell?.relaunch?.()}>{t("Restart to apply")}</button>}
        </label>}
        {!mac && <div className="window-controls">
          <button type="button" title={t("Minimize")} onClick={() => window.skydiveShell?.minimizeSettings()}>—</button>
          <button type="button" title={t("Close Settings")} onClick={() => window.skydiveShell?.closeSettings()}>✕</button>
        </div>}
      </header>
      {initial ? <SettingsEditor http={initial.http} token={initial.token} initial={initial.settings} protocols={initial.protocols} mac={mac} /> :
        <main className="loading">{error ? <>
          <p>{t("Couldn't read the local configuration. Check the local service.")}</p>
          <button className="btn" type="button" onClick={() => { setError(false); setAttempt(n => n + 1); }}>{t("Reload")}</button>
        </> : t("Loading settings…")}</main>}
    </div>
  );
}
