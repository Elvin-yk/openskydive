import React, { useEffect, useRef, useState } from "react";
import { LANGUAGES, sentences, t } from "../shared/i18n";
import { HoloPanel } from "./HoloPanel";
import { Holo4Panel } from "./Holo4Panel";
import { Qwen4Panel } from "./Qwen4Panel";
import { LocalAsrPanel } from "./LocalAsrPanel";
import { FlashDiagnostics } from "./FlashDiagnostics";
import { SettingsImport } from "./SettingsImport";
import {
  activeGateway, architectureFor, canShareControls, changeProfile, CONNECTION_PRESETS, connectionDraft,
  draftVoice, editConnection, holo4ProbeNotice, isQwen4Profile, isVisualGatewayProfile, localAsrError, qwen4ProbeNotice,
  settingsPatch, speechEndpoint, usesLocalAsr, type ConnectionDraft,
} from "../shared/connection";
import { Orb } from "../shared/Orb";
import type { ClientSettings, GatewayTestResult } from "../shared/types";
import {
  ApiFields, CHECK_HINT, Destinations, GatewayFields, LogLink, Toggle, useApiCheck, VoiceFields, type Editor, type Protocols,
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
        <Toggle label={t("Allow verified clicks through Windows controls")} checked={d.nativeControls}
          change={nativeControls => update({ nativeControls })} />
        <p>{t("Works with buttons, checkboxes and selectable items. The pointer position is still corrected when this is off. Stops when the result of a native action is uncertain.")}</p>
        {d.nativeControls && <p>{t("Older Windows lists and items of unknown origin use a mouse click, and the target is checked.")}</p>}
        {d.nativeControls && d.localFast && <p>{t("With L0 on, this computer can select one item, or check and uncheck it, by its exact name. It stops if there isn't a single match.")}</p>}
        <p>{t("Editor focus is checked for each entry. Supported controls can verify newly typed text on this computer. Turn off control assistance to stop this.")}</p>
      </>)}
  </>;
}

function ExecutionFields({ saved, draft: d, update }: Editor) {
  const speechText = d.profile === "continuous" && ["stream", "gateway"].includes(draftVoice(d, saved));
  const shortcutLabel = architectureFor(d.profile) === "A" ? t("L0 local shortcuts")
    : speechText ? t("L0 local shortcuts · Keyboard and final transcripts") : t("L0 local shortcuts · Keyboard only");
  return (
    <section>
      <h3>{t("Observe and act")}</h3>
      <label className="field">
        {t("Policy")}
        <select value={d.policy} onChange={e => update({ policy: e.target.value as ClientSettings["policy"] })}>
          <option value="guide">{t("Guide only · Marks positions")}</option>
          <option value="strict">{t("Strict · Confirms more actions")}</option>
          <option value="balanced">{t("Balanced · Confirms sensitive actions")}</option>
          <option value="permissive">{t("Permissive · Keeps essential checks")}</option>
          <option value="off">{t("Turn off all safeguards · Unsafe")}</option>
        </select>
      </label>
      {d.policy === "off" && <p className="safety-warning" role="alert">
        <strong>{t("Warning: unsafe mode.")}</strong>{t("This turns off confirmations and blocking (including destructive commands), second-model review, pausing when you move the mouse, window focus protection and loop protection. The agent acts on the desktop directly and can cause permanent data loss or leak sensitive information. Use it only in a controlled environment you are authorized to use. The other policies keep the default safeguards.")}
      </p>}
      <Toggle label={t("Vision only, using just the screen")} checked={d.visionOnly} change={visionOnly => update({ visionOnly })} />
      {d.visionOnly ? <p>{t("Vision only turns off L0 shortcuts and control assistance. Turn off “Vision only” to set them separately.")}</p> : <>
        <Toggle label={t("Use controls on this computer to locate and verify")} checked={d.anchor} change={anchor => update({ anchor })} />
        <WindowsControls saved={saved} draft={d} update={update} />
        <Toggle label={shortcutLabel} checked={d.localFast} change={localFast => update({ localFast })} />
        <p>{d.policy === "off"
          ? t("Saying just “Open browser” can use L0. Naming a taskbar icon or asking for a search goes to the model. Safeguards are off, so shortcuts skip safety confirmation.")
          : t("Saying just “Open browser” can use L0. Naming a taskbar icon or asking for a search goes to the model. Shortcuts go through the same safety checks.")}</p>
        {d.localFast && d.policy !== "guide" && typeof saved.local_macros === "boolean" && <>
          <Toggle label={t("Local combined actions · Typing and editing in editors")} checked={d.localMacros}
            change={localMacros => update({ localMacros })} />
          {architectureFor(d.profile) === "A" && saved.windows_uia &&
            <p>{t("With control assistance, focus protection and mouse takeover on, you can type at the cursor, append to the end or replace all text in the current Notepad document. You review dictated text first, and replacing everything by voice needs a separate confirmation. Deleting or repeating text that appears only once needs confirmation each time before the short document is read back on this computer.")}</p>}
        </>}
      </>}
      {d.profile === "continuous" && <>
        <Toggle label={t("Include the previous screen in each request")} checked={d.previousFrame} change={previousFrame => update({ previousFrame })} />
        <p>{t("When off, streaming continues and each turn uses only the current screen. Including the previous screen needs model support and can add delay.")}</p>
      </>}
      <Toggle label={t("Pause when I move the mouse")} checked={d.takeover} change={takeover => update({ takeover })} />
      <Toggle label={t("Mark action positions automatically")} checked={d.overlay} change={overlay => update({ overlay })} />
      <details>
        <summary>{t("Advanced")}</summary>
        <div className="stack">
          <label className="field">
            {t("Maximum steps per task")}
            <input type="number" min="1" max="200" value={d.maxSteps} onChange={e => update({ maxSteps: e.target.value })} />
          </label>
          <Toggle label={t("Parse complete actions while streaming")} checked={d.stream} change={stream => update({ stream })} />
          {(d.profile !== null || d.provider !== "codex") && <>
            <Toggle label={t("Allow an extra safety review by a model")} checked={d.monitor} change={monitor => update({ monitor })} />
            {d.monitor && <p>{t("Sends the task and an action summary only if a review model is set up. Local rules always apply.")}</p>}
          </>}
          <Toggle label={t("Protect the focus of the front window")} checked={d.focus} change={focus => update({ focus })} />
          {d.focus && <label className="field">
            {t("Extra protected window keywords")}
            <input value={d.protectedWindows} placeholder={t("Separate with commas")}
              onChange={e => update({ protectedWindows: e.target.value })} />
          </label>}
          <Toggle label={t("Record actions and screenshots on this computer")} checked={d.record} change={record => update({ record })} />
          <p>{t("Recording starts with the next task. Turning this off and saving stops the current recording. Saved recordings stay on this computer.")}</p>
          {d.record && <p>{t("Recordings contain task text, screenshots and actions, and may include sensitive information. Don't share them as they are.")}</p>}
        </div>
      </details>
    </section>
  );
}

type Notice = { ok: boolean; text: string };

function SettingsEditor({ http, initial, protocols }: { http: string; initial: ClientSettings; protocols: Protocols }) {
  const [saved, setSaved] = useState(initial);
  const [draft, setDraft] = useState(() => connectionDraft(initial));
  const previousA = useRef(architectureFor(draft.profile) === "B" ? null : draft.profile);
  const previousB = useRef(architectureFor(draft.profile) === "B" ? draft.profile : "continuous");
  const [busy, setBusy] = useState<"test" | "voice" | "save" | null>(null);
  const [probeResult, setTest] = useState<Notice | null>(null);
  const [gatewayTest, setGatewayTest] = useState<GatewayTestResult | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [dirty, setDirty] = useState(false);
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

  function choose(profile: string | null) {
    if (draft.profile === profile) return;
    if (!live) previousA.current = draft.profile;
    else previousB.current = draft.profile;
    update(changeProfile(draft, profile));
  }

  function reset(s: ClientSettings) {
    setSaved(s);
    const next = connectionDraft(s);
    setDraft(next);
    if (architectureFor(next.profile) === "A") previousA.current = next.profile;
    else previousB.current = next.profile;
    setDirty(false);
    setNotice(null);
    clearTest();
  }

  const editor: Editor = { saved, draft, update };
  const api = useApiCheck(http, draft, saved, update);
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
        method: "POST", headers: { "Content-Type": "application/json" },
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
        method: "POST", headers: { "Content-Type": "application/json" },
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
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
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

  return (
    <>
      <main className="content">
        <fieldset disabled={!!busy}>
          <div className="row section-title">
            <h2>{t("Inference architecture")}</h2>
            <span>{t("Applies after you save")}</span>
            <SettingsImport http={http} saved={saved} dirty={dirty} onApplied={next => {
              reset(next);
              setNotice({ ok: true, text: t("Connection backed up and imported. Voice is off.") });
            }} />
          </div>
          <div className="architectures" role="group" aria-label={t("Inference architecture")}>
            <button type="button" aria-pressed={!live} onClick={() => { if (live) choose(previousA.current); }}>
              <span className="letter">A</span>
              <span><strong>{t("Turn-based")}</strong><small>{t("Typed or spoken instructions, one screenshot per step")}</small></span>
              <i />
            </button>
            <button type="button" aria-pressed={live} onClick={() => { if (!live) choose(previousB.current); }}>
              <span className="letter">B</span>
              <span><strong>{t("Continuous session")} <em>{t("Experimental")}</em></strong><small>{t("Continuous video · Native voice or transcription")}</small></span>
              <i />
            </button>
          </div>

          <div className="columns">
            <div className="stack">
              <section>
                <div className="row"><h3>{live ? t("Session preset") : t("Connection preset")}</h3>
                  {legacy && <span className="badge">{t("Compatible · {profile}", { profile: draft.profile })}</span>}
                </div>
                <div className="segments" role="group" aria-label={t("Connection preset")}>
                  {CONNECTION_PRESETS.filter(p => p.architecture === (live ? "B" : "A")).map(p =>
                    <button type="button" key={p.name} aria-pressed={p.profile === draft.profile || (legacy && p.profile === "step")}
                      onClick={() => choose(p.profile)}>{p.name}</button>)}
                </div>
                {direct ? <ApiFields {...editor} protocols={protocols} models={api.models} /> : <GatewayFields {...editor} />}
                {direct && draft.output === "flash" && saved.openai_json_format === "flash" &&
                  !saved.openai_tool_calling && !saved.gateway_url && !dirty &&
                  <FlashDiagnostics http={http} revision={saved.connection_revision} />}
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
                {(!direct || (draft.provider && !["mock", "codex"].includes(draft.provider))) && (
                  <div className="test">
                    <button type="button" className="btn" onClick={probe}>
                      {busy === "test" ? t("Checking…") : direct ? t("Check connection")
                        : isQwen4Profile(draft.profile) ? t("Test Qwen4 gateway")
                        : isVisualGatewayProfile(draft.profile) ? t("Test Holo4 gateway") : t("Test gateway")}
                    </button>
                    {test ? <p role="status" className={test.ok ? "ok" : "error"}>{test.text}{!test.ok && <>{" "}<LogLink /></>}</p> : direct && <p>{CHECK_HINT}</p>}
                  </div>
                )}
              </section>
              <Qwen4Panel {...editor} probe={gatewayTest} />
              <Holo4Panel {...editor} probe={gatewayTest} />
              <section>
                <h3>{draft.profile === "native-realtime" ? t("Native voice") : t("Input and speech")}</h3>
                <VoiceFields {...editor} capabilities={probeCaps} />
                {usesLocalAsr(draft, saved) && <LocalAsrPanel key={saved.connection_revision}
                  http={http} saved={saved} onDownload={() => setSpeechTest(null)} />}
                {(voice === "stream" || voice === "gateway") &&
                  <div className="test">
                    <button type="button" className="btn" onClick={probeSpeech}>
                      {busy === "voice" ? t("Checking…") : t("Test streaming transcription")}
                    </button>
                    {speechTest && <p role="status" className={speechTest.ok ? "ok" : "error"}>{speechTest.text}</p>}
                  </div>}
              </section>
            </div>
            <div className="stack">
              <Destinations {...editor} />
              {saved.holo_supported && !(direct && draft.provider === "codex") &&
                <HoloPanel key={saved.connection_revision} http={http} dirty={dirty} {...editor} />}
              <ExecutionFields {...editor} />
              <div className="key-hint"><kbd>Ctrl/Cmd</kbd> + <kbd>Shift</kbd> + <kbd>X</kbd> {t("Emergency stop")}</div>
            </div>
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
  const [initial, setInitial] = useState<{ http: string; settings: ClientSettings; protocols: Protocols } | null>(null);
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
        const [settings, protocols] = await Promise.all(["settings", "providers"].map(async resource => {
          const res = await fetch(`${http}/api/${resource}`, { signal });
          if (!res.ok) throw new Error(res.statusText);
          return res.json();
        }));
        if (!signal.aborted) setInitial({ http, settings, protocols });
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
        {window.skydiveShell && <button type="button" className="link" onClick={() => window.skydiveShell?.openInspector()}>{t("Web console ↗")}</button>}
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
      {initial ? <SettingsEditor http={initial.http} initial={initial.settings} protocols={initial.protocols} /> :
        <main className="loading">{error ? <>
          <p>{t("Couldn't read the local configuration. Check the local service.")}</p>
          <button className="btn" type="button" onClick={() => { setError(false); setAttempt(n => n + 1); }}>{t("Reload")}</button>
        </> : t("Loading settings…")}</main>}
    </div>
  );
}
