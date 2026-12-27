import React, { useEffect, useRef, useState } from "react";
import { LANGUAGES, sentences, t } from "../shared/i18n";
import { LocalAsrPanel } from "./LocalAsrPanel";
import { daemonHeaders } from "../shared/client";
import {
  activeGateway, API_SERVICES, applyUiMode, architectureFor, canShareControls, changeProfile, checkable, connectionChanged, connectionDraft,
  draftVoice, editConnection, hasAdvancedConfig, isVisualGatewayProfile,
  localAKindOf, localAsrError, localAsrFields, qwen4ProbeNotice, settingsPatch, speechEndpoint, uiModeOf, usesLocalAsr,
  type ConnectionDraft, type UiMode,
} from "../shared/connection";
import { Orb } from "../shared/Orb";
import { POLICIES } from "../shared/policy";
import type { ClientSettings, GatewayTestResult } from "../shared/types";
import {
  ApiAdvancedFields, ApiFields, CHECK_HINT, CompactDestinations, GatewayFields, LocalAFields, LogLink,
  SimpleLocalFields, SimpleVoiceToggle, Toggle, useApiCheck, VoiceFields, type Editor, type Protocols,
} from "./ConnectionForm";

const DEFAULT_HTTP = "http://127.0.0.1:9998";

function WindowsControls({ saved, draft: d, update }: Editor) {
  const uia = saved.windows_uia;
  if (!uia || uia.status === "unavailable" || typeof saved.share_controls !== "boolean") return null;
  if (canShareControls(d, saved)) {
    return <>
      <Toggle label={t("Share control summaries with the action model")} checked={d.shareControls}
        change={shareControls => update({ shareControls })} />
      <p>{t("Each action request can include the type, name and center of up to 48 controls in the front window along with the screenshot. Names can contain private information. You need to turn this on again after switching connections.")}</p>
    </>;
  }
  const supported = d.profile === null ? d.provider !== "mock"
    : d.profile === "step" || d.profile === "continuous" || isVisualGatewayProfile(d.profile) ||
      (d.profile === saved.gateway_profile && saved.connection?.mode === "step");
  return supported ? <p>{t("Save the new connection first, then turn on control summary sharing for it.")}</p> : null;
}

function PolicyField({ draft: d, update }: Editor) {
  const chosen = POLICIES.find(({ id }) => id === d.policy);
  return (
    <>
      <div className="segments three" role="group" aria-label={t("Permissions")}>
        {POLICIES.map(({ id, name }) =>
          <button key={id} type="button" aria-pressed={id === d.policy} onClick={() => update({ policy: id })}>{name}</button>)}
      </div>
      {chosen && <p>{chosen.detail}</p>}
      {d.policy === "permissive" && <p>{t("Works automatically and blocks only high-risk actions. This was set in Advanced settings.")}</p>}
      {d.policy === "off" && <p className="safety-warning" role="alert">
        <strong>{t("Warning: unsafe mode.")}</strong>{t("This turns off confirmations and blocking (including destructive commands), second-model review, pausing when you move the mouse, window focus protection and loop protection. The agent acts on the desktop directly and can cause permanent data loss or leak sensitive information. Use it only in a controlled environment you are authorized to use. The other policies keep the default safeguards.")}
      </p>}
    </>
  );
}

function ExecutionFields({ saved, draft: d, update }: Editor) {
  return (
    <section>
      <h3>{t("Safety, privacy and limits")}</h3>
      <label className="field">
        {t("Safeguards")}
        <select value={d.policy === "permissive" || d.policy === "off" ? d.policy : ""}
          onChange={e => update({ policy: (e.target.value || "balanced") as ClientSettings["policy"] })}>
          <option value="">{t("Follow the choice under Permissions")}</option>
          <option value="permissive">{t("Work automatically, block only high-risk actions")}</option>
          <option value="off">{t("Turn off all safeguards · Unsafe")}</option>
        </select>
      </label>
      <Toggle label={t("Pause immediately when I move the mouse")} checked={d.takeover} change={takeover => update({ takeover })} />
      <label className="field">
        {t("Maximum steps per task")}
        <input type="number" min="1" max="200" value={d.maxSteps} onChange={e => update({ maxSteps: e.target.value })} />
      </label>
      <Toggle label={t("Vision only, using just the screen")} checked={d.visionOnly} change={visionOnly => update({ visionOnly })} />
      {!d.visionOnly && <WindowsControls saved={saved} draft={d} update={update} />}
      <Toggle label={t("Protect the focus of the front window")} checked={d.focus} change={focus => update({ focus })} />
      {d.focus && <label className="field">
        {t("Extra protected window keywords")}
        <input value={d.protectedWindows} placeholder={t("Separate with commas")}
          onChange={e => update({ protectedWindows: e.target.value })} />
      </label>}
      <Toggle label={t("Record actions and screenshots on this computer")} checked={d.record} change={record => update({ record })} />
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
  const [fetchVoice, setFetchVoice] = useState(false);
  const [closing, setClosing] = useState(false);
  const content = useRef<HTMLElement | null>(null);
  const mode = uiModeOf(draft);
  const live = architectureFor(draft.profile) === "B";
  const direct = draft.profile === null;
  const legacy = !live && !direct && draft.profile !== "step" && !isVisualGatewayProfile(draft.profile);
  const probeCaps = gatewayTest ? (gatewayTest.capabilities ?? {}) : undefined;
  const voice = draftVoice(draft, saved, probeCaps);
  const [speechTest, setSpeechTest] = useState<Notice | null>(null);

  useEffect(() => {
    const again = () => { if (document.hidden) setClosing(false); };
    document.addEventListener("visibilitychange", again);
    const off = window.skydiveShell?.onConfirmCloseSettings?.(() => setClosing(true));
    return () => { document.removeEventListener("visibilitychange", again); off?.(); };
  }, []);
  // The HUD and menus can change the permission while this window is open. Keep a choice made here.
  useEffect(() => {
    const refresh = async () => {
      try {
        const res = await fetch(`${http}/api/settings`, { headers: daemonHeaders(token) });
        if (!res.ok) return;
        const { policy } = await res.json() as ClientSettings;
        if (policy === saved.policy) return;
        setSaved(s => ({ ...s, policy }));
        setDraft(d => d.policy === saved.policy ? { ...d, policy } : d);
      } catch { /* Saving reports a lost connection. */ }
    };
    const onFocus = () => void refresh();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [http, token, saved.policy]);
  // Once the question is on screen, closing again goes ahead.
  useEffect(() => { window.skydiveShell?.setSettingsUnsaved?.(dirty && !closing); }, [dirty, closing]);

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
    setClosing(false);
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
      ...voicePatch,
    });
  }

  function chooseLocalTab() {
    if (mode !== "cloud_a") return;
    if (lastLocalKind.current === "ollama") chooseOllama();
    else chooseMode("local_b");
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
  const needsCheck = checkable(draft) && connectionChanged(draft, saved);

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
      setSpeechTest({ ok: true, text: sentences(`${result.backend} · ${t("Transcription test passed.")}`, t("No audio was sent.")) });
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
        const check = qwen4ProbeNotice(result, draft);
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

  async function save(skipCheck = false) {
    if (busy) return false;
    setNotice(null);
    try {
      let patch = settingsPatch(draft, saved, probeCaps);
      if (needsCheck && !skipCheck) {
        setBusy("test");
        const check = await api.run();
        if (!check?.notice.ok) {
          content.current?.scrollTo(0, 0);
          setNotice({ ok: false, text: t("Not saved. The model connection needs a fix.") });
          return false;
        }
        patch = settingsPatch({ ...draft, model: check.model }, saved, probeCaps);
      }
      setBusy("save");
      const voiceTurnedOn = usesLocalAsr(draft, saved) && !saved.local_asr?.enabled;
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT", headers: daemonHeaders(token, { "Content-Type": "application/json" }), body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || t("Couldn't save."));
      reset(data);
      setFetchVoice(voiceTurnedOn);
      setNotice({ ok: true, text: data.persist_settings === false ? t("Applied for this run only") : t("Settings saved and applied") });
      return true;
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : t("Can't reach the local service.") });
      return false;
    } finally {
      setBusy(null);
    }
  }

  async function finishClosing(keep: boolean) {
    if (keep && !await save()) {
      setClosing(false);
      return;
    }
    if (!keep) reset(saved);
    window.skydiveShell?.closeSettings();
    setClosing(false);
  }

  const mod = mac ? "⌘" : "Ctrl";
  return (
    <>
      <main className="content" ref={content}>
        <fieldset disabled={!!busy}>
          <div className="settings-stack">
            <section className="card">
              <div className="row card-head">
                <h2>{t("AI model")}</h2>
                {mode === "local_a" && legacy && <span className="badge">{t("Compatible · {profile}", { profile: draft.profile })}</span>}
                {(!direct || checkable(draft)) && <button type="button" className="link" onClick={probe}>
                  {busy === "test" ? t("Checking…") : t("Check connection")}</button>}
              </div>
              <div className="segments" role="group" aria-label={t("Connection mode")}>
                <button type="button" aria-pressed={mode === "cloud_a"} onClick={() => chooseMode("cloud_a")}>{t("Cloud service (Recommended)")}</button>
                <button type="button" aria-pressed={mode !== "cloud_a"} onClick={chooseLocalTab}>{t("Run on this computer")}</button>
              </div>
              {mode === "cloud_a" ? (
                <ApiFields {...editor} cloudOnly minimal protocols={protocols} models={api.models} failed={api.notice?.ok === false}
                  onSubmit={() => { if (dirty) void save(); }} />
              ) : (
                <SimpleLocalFields {...editor} mode={mode} onChooseFullDuplex={() => chooseMode("local_b")}
                  onChooseOllama={chooseOllama} models={api.models} />
              )}
              {test ? <div className="test">
                <p role="status" className={test.ok ? "ok" : "error"}>{test.text}{!test.ok && <>
                  {needsCheck && <>{" "}<button type="button" className="link" onClick={() => void save(true)}>{t("Save without checking")}</button></>}
                  {" "}<LogLink /></>}</p>
              </div> : needsCheck && <p>{CHECK_HINT}</p>}
            </section>

            <section className="card">
              <div className="row card-head">
                <h2>{t("Voice")}</h2>
              </div>
              <SimpleVoiceToggle {...editor} mode={mode} capabilities={probeCaps} />
              {usesLocalAsr(draft, saved) && <LocalAsrPanel key={saved.connection_revision}
                http={http} token={token} saved={saved} autoDownload={fetchVoice} />}
            </section>

            <section className="card">
              <div className="row card-head">
                <h2>{t("Permissions")}</h2>
              </div>
              <PolicyField {...editor} />
            </section>

            <CompactDestinations {...editor} />

            <details className="advanced-quiet">
              <summary>{t("Keyboard shortcuts")}</summary>
              <dl className="shortcuts-list">
                <div><dt>{t("Open or close input box")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>{t("Space")}</kbd></dd></div>
                <div><dt>{t("Start or stop speaking")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>V</kbd></dd></div>
                <div><dt>{t("Stop immediately")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>X</kbd></dd></div>
                <div><dt>{t("Change permissions in the input box")}</dt><dd><kbd>{mod}</kbd><kbd>1</kbd><kbd>2</kbd><kbd>3</kbd></dd></div>
                <div><dt>{t("Collapse window · Double-press to stop")}</dt><dd><kbd>Esc</kbd></dd></div>
                <div><dt>{t("Allow or deny a confirmation")}</dt><dd><kbd>Y</kbd><span>/</span><kbd>N</kbd></dd></div>
              </dl>
            </details>

            <details className="advanced-quiet" open={advancedOpen} onToggle={e => setAdvancedOpen(e.currentTarget.open)}>
              <summary>{t("Advanced settings")}</summary>
              <div className="stack">
                {(mode === "local_a" || mode === "local_b" || (direct && ["openai", "deepseek"].includes(draft.provider))) && (
                  <section>
                    <h3>{t("Connection and output")}</h3>
                    {mode === "local_a" && <LocalAFields {...editor} protocols={protocols} models={api.models} />}
                    {mode === "local_b" && <GatewayFields {...editor} />}
                    {direct && ["openai", "deepseek"].includes(draft.provider) && <ApiAdvancedFields {...editor} />}
                  </section>
                )}
                <section>
                  <h3>{t("Voice and speech details")}</h3>
                  <VoiceFields {...editor} capabilities={probeCaps} />
                  {(voice === "stream" || voice === "gateway") && !usesLocalAsr(draft, saved) && (
                    <div className="test">
                      <button type="button" className="btn" onClick={probeSpeech}>
                        {busy === "voice" ? t("Checking…") : t("Test voice")}
                      </button>
                      {speechTest && <p role="status" className={speechTest.ok ? "ok" : "error"}>{speechTest.text}</p>}
                    </div>
                  )}
                </section>
                <ExecutionFields {...editor} />
              </div>
            </details>
          </div>
        </fieldset>
      </main>
      <footer>
        <span role="status" className={closing ? "ask" : notice ? (notice.ok ? "ok" : "error") : ""}>
          {closing ? t("Save your changes before closing?") : notice?.text || (dirty ? t("Unsaved changes") : saved.persist_settings === false ? t("Applies to this run only") : t("Keys are saved in the local configuration"))}
        </span>
        {dirty && <button className="btn subtle" type="button" disabled={!!busy} onClick={() => closing ? void finishClosing(false) : reset(saved)}>
          {closing ? t("Don't save") : t("Discard changes")}</button>}
        <button className="btn primary" type="button" onClick={() => void (closing ? finishClosing(true) : save())} disabled={!!busy || !dirty}>
          {busy === "save" ? t("Saving…") : busy === "test" ? t("Checking…") : closing ? t("Save and close") : needsCheck ? t("Check and save") : t("Save and apply")}
        </button>
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [shared, setShared] = useState(false);
  useEffect(() => window.skydiveShell?.onSharingChanged?.(setShared), []);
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
