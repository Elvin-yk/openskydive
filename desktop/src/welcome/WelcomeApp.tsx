import React, { useEffect, useRef, useState } from "react";
import {
  ApiFields, CHECK_HINT, CompactDestinations, LogLink, SimpleLocalFields, SimpleVoiceToggle,
  useApiCheck, type Editor, type Protocols,
} from "../settings/ConnectionForm";
import { LocalAsrPanel } from "../settings/LocalAsrPanel";
import {
  activeGateway, API_SERVICES, applyUiMode, changeProfile, connectionDraft, draftVoice, editConnection,
  initialWelcomeDraft, localAKindOf, localAsrFields, settingsPatch, uiModeOf,
  type ConnectionDraft, type UiMode,
} from "../shared/connection";
import { daemonHeaders } from "../shared/client";
import { t } from "../shared/i18n";
import { CheckIcon } from "../shared/icons";
import { Orb } from "../shared/Orb";
import type { ClientSettings, DesktopAccess, GatewayTestResult } from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:9998";

type Step = "intro" | "access" | "model" | "ready";
type Notice = { ok: boolean; text: string };
type AccessKind = "screen" | "accessibility" | "microphone";

const ACCESS: { kind: AccessKind; name: string; why: string; optional?: boolean }[] = [
  { kind: "screen", name: t("Screen Recording"), why: t("Lets it see the screen, so it knows where to click.") },
  { kind: "accessibility", name: t("Accessibility"), why: t("Lets it move the mouse and type. Leave it off if you only want it to point things out.") },
  { kind: "microphone", name: t("Microphone"), why: t("Lets you speak instead of typing."), optional: true },
];

const POLICIES: { id: ClientSettings["policy"]; name: string; detail: string }[] = [
  { id: "guide", name: t("Just show me"), detail: t("It circles the spot and you click. Good for a first try.") },
  { id: "strict", name: t("Ask me more often"), detail: t("It can act, and more steps need your confirmation.") },
  { id: "balanced", name: t("Go ahead"), detail: t("It keeps working and stops to ask before sensitive steps.") },
];

async function send<T>(url: string, method: string, body: unknown, token = ""): Promise<T> {
  const res = await fetch(url, { method, headers: daemonHeaders(token, { "Content-Type": "application/json" }), body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok || data.ok === false) throw new Error(data.error || t("Service unavailable. Check the address and key."));
  return data;
}

const message = (error: unknown) => error instanceof Error ? error.message : t("Can't reach the local service.");

function AccessStep({ access, refresh }: { access: DesktopAccess; refresh: () => void }) {
  const shell = window.skydiveShell?.welcome;
  const [asked, setAsked] = useState(false);
  useEffect(() => {
    const timer = window.setInterval(refresh, 1500);
    return () => window.clearInterval(timer);
  }, [refresh]);
  return (
    <>
      <h1>{t("Let it see and control the screen")}</h1>
      <p className="lead">{t("macOS asks about each one. You can turn them off at any time in System Settings → Privacy & Security.")}</p>
      <ul className="access">
        {ACCESS.map(({ kind, name, why, optional }) => {
          const granted = access.permissions?.[kind] === "granted";
          return (
            <li key={kind}>
              <div><strong>{name}{optional && <small>{t("Optional")}</small>}</strong><p>{why}</p></div>
              {granted ? <span className="granted"><CheckIcon size={15} />{t("Allowed")}</span>
                : <button type="button" className="btn" aria-label={t("Allow {name}", { name })}
                    onClick={() => { setAsked(true); void shell?.requestAccess(kind).then(refresh); }}>{t("Allow")}</button>}
            </li>
          );
        })}
      </ul>
      {!access.packaged && <p className="hint">{t("You started OpenSkydive from a terminal. In System Settings, turn on the terminal app you use.")}</p>}
      {asked && <p className="hint">{t("Turned it on but nothing changed here? macOS may need the app to restart.")}
        <button type="button" className="link" onClick={() => shell?.relaunch()}>{t("Restart OpenSkydive")}</button></p>}
    </>
  );
}

/** Codex uses its own login and the script needs no service, so neither has an address to check. */
const checkable = (draft: ConnectionDraft) => draft.profile === null && !["codex", "mock", ""].includes(draft.provider);

function ModelStep({ http, token, editor, mode, onChooseMode, onChooseLocalTab, onChooseOllama, protocols, busy, setBusy, api, skipCheck }: {
  http: string; token: string; editor: Editor; mode: UiMode; onChooseMode: (mode: UiMode) => void;
  onChooseLocalTab: () => void; onChooseOllama: () => void;
  protocols: Protocols; busy: boolean; setBusy: (busy: boolean) => void;
  api: ReturnType<typeof useApiCheck>; skipCheck: () => void;
}) {
  const { draft, saved, update } = editor;
  const direct = draft.profile === null;
  const voice = draftVoice(draft, saved);
  const [result, setResult] = useState<Notice | null>(null);
  const change = (fields: Partial<ConnectionDraft>) => {
    setResult(null);
    update(fields);
  };
  const chooseCloud = () => {
    setResult(null);
    api.clear();
    onChooseMode("cloud_a");
  };
  const chooseLocal = () => {
    setResult(null);
    api.clear();
    onChooseLocalTab();
  };
  const probe = async () => {
    setBusy(true);
    setResult(null);
    try {
      const gw = activeGateway(draft);
      const res = await send<GatewayTestResult>(`${http}/api/gateway/test`, "POST", {
        gateway_url: gw.url.trim(), gateway_token: gw.token.trim() || undefined,
        gateway_profile: draft.profile, voice_input: voice,
      }, token);
      if (draft.profile === "continuous") {
        if (res.capabilities?.continuous !== "continuous.v1" || !res.capabilities.live_vision ||
            (voice === "native" && !res.capabilities.incremental_audio)) {
          setResult({ ok: false, text: t("The gateway didn't confirm continuous video or the selected audio. Check the service version and model.") });
          return;
        }
        setResult({ ok: true, text: voice === "native"
          ? t("Continuous video and native voice negotiated · {latency_ms} ms. No video or speech was sent.", { latency_ms: res.latency_ms })
          : t("Continuous video negotiated · {latency_ms} ms. No video or speech was sent.", { latency_ms: res.latency_ms }) });
        return;
      }
      const step = !res.modes?.length || res.modes.includes("step");
      setResult(step ? { ok: true, text: t("Gateway connected · {latency_ms} ms. You'll see what the model can do once you run a task.", { latency_ms: res.latency_ms }) }
        : { ok: false, text: t("The gateway is connected but doesn't declare step mode.") });
    } catch (error) {
      setResult({ ok: false, text: message(error) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <h1>{t("Connect a model")}</h1>
      <p className="lead">{t("Choose a cloud service and paste your key, or run directly on this computer.")}</p>
      <div className="segments" role="group" aria-label={t("Connection mode")}>
        <button type="button" aria-pressed={mode === "cloud_a"} onClick={chooseCloud}>{t("Cloud service (Recommended)")}</button>
        <button type="button" aria-pressed={mode !== "cloud_a"} onClick={chooseLocal}>{t("Run on this computer")}</button>
      </div>
      <div className="form">
        {mode === "cloud_a" ? (
          <ApiFields saved={saved} draft={draft} update={change} cloudOnly minimal protocols={protocols} models={api.models} />
        ) : (
          <SimpleLocalFields saved={saved} draft={draft} update={change} mode={mode}
            onChooseFullDuplex={() => { setResult(null); api.clear(); onChooseMode("local_b"); }}
            onChooseOllama={() => { setResult(null); api.clear(); onChooseOllama(); }}
            models={api.models} />
        )}
        <SimpleVoiceToggle saved={saved} draft={draft} update={change} mode={mode} />
        {!direct && <div className="test">
          <button type="button" className="btn" disabled={busy} onClick={() => void probe()}>{busy ? t("Checking…") : t("Check connection")}</button>
          {result && <p role="status" className={result.ok ? "ok" : "error"}>{result.text}</p>}
        </div>}
        {checkable(draft) && (!api.notice ? <p>{CHECK_HINT}</p>
          : <p role="status" className={api.notice.ok ? "ok" : "error"}>{api.notice.text}{" "}
              {!api.notice.ok && <button type="button" className="link" onClick={skipCheck}>{t("Save without checking")}</button>}{" "}
              {!api.notice.ok && <LogLink />}</p>)}
      </div>
      <CompactDestinations saved={saved} draft={draft} update={change} />
    </>
  );
}

function ReadyStep({ policy, choose, mac, http, token, saved }: {
  policy: ClientSettings["policy"]; choose: (policy: ClientSettings["policy"]) => void; mac: boolean;
  http: string; token: string; saved: ClientSettings;
}) {
  const mod = mac ? "⌘" : "Ctrl";
  return (
    <>
      <h1>{t("How far should it go the first time?")}</h1>
      <div className="policies" role="radiogroup" aria-label={t("Policy")}>
        {POLICIES.map(({ id, name, detail }) =>
          <label key={id} className={policy === id ? "selected" : ""}>
            <input type="radio" name="policy" checked={policy === id} onChange={() => choose(id)} />
            <span><strong>{name}</strong><small>{detail}</small></span>
          </label>)}
      </div>
      {saved.local_asr?.enabled && (
        <LocalAsrPanel key={saved.connection_revision} http={http} token={token} saved={saved} onDownload={() => undefined} />
      )}
      <dl className="keys">
        <div><dt>{t("Open the input box")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>{t("Space")}</kbd></dd></div>
        <div><dt>{t("Start or stop speaking")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>V</kbd></dd></div>
        <div><dt>{t("Stop immediately")}</dt><dd><kbd>{mod}</kbd><kbd>Shift</kbd><kbd>X</kbd></dd></div>
      </dl>
    </>
  );
}

export function WelcomeApp() {
  const shell = window.skydiveShell?.welcome;
  const [http, setHttp] = useState("");
  const [token, setToken] = useState("");
  const [saved, setSaved] = useState<ClientSettings | null>(null);
  const [draft, setDraft] = useState<ConnectionDraft | null>(null);
  const [protocols, setProtocols] = useState<Protocols>({});
  const [access, setAccess] = useState<DesktopAccess | null>(null);
  const [step, setStep] = useState<Step>(() => location.hash === "#model" ? "model" : "intro");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const main = useRef<HTMLElement | null>(null);
  const lastCloud = useRef<ConnectionDraft | null>(null);
  const lastLocalA = useRef<ConnectionDraft | null>(null);
  const lastLocalKind = useRef<"local_b" | "ollama">("local_b");

  const refresh = React.useCallback(() => {
    void shell?.access().then(setAccess).catch(() => undefined);
  }, [shell]);

  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const config = await window.skydiveShell?.getConfig();
        const base = (config?.daemonHttp || DEFAULT_HTTP).replace(/\/$/, "");
        const tok = config?.daemonToken || "";
        const [settings, providers] = await Promise.all(["settings", "providers"].map(async name => {
          const res = await fetch(`${base}/api/${name}`, { headers: daemonHeaders(tok) });
          if (!res.ok) throw new Error();
          return res.json();
        }));
        if (!live) return;
        const initial = initialWelcomeDraft(settings);
        setHttp(base);
        setToken(tok);
        setSaved(settings);
        setDraft(initial);
        lastCloud.current = uiModeOf(initial) === "cloud_a" ? initial : null;
        lastLocalA.current = uiModeOf(initial) === "local_a" ? initial : null;
        lastLocalKind.current = uiModeOf(initial) === "local_a" && localAKindOf(initial) === "ollama" ? "ollama" : "local_b";
        setProtocols(providers);
      } catch {
        if (live) setError(t("Couldn't read the local configuration. Restart OpenSkydive."));
      }
    })();
    refresh();
    return () => { live = false; };
  }, [refresh]);

  useEffect(() => { main.current?.scrollTo(0, 0); }, [step]);

  // Only macOS gates these per application. Elsewhere the step has nothing to ask.
  const steps: Step[] = access?.permissions ? ["intro", "access", "model", "ready"] : ["intro", "model", "ready"];
  const index = Math.max(0, steps.indexOf(step));

  const save = async (fields: Partial<ConnectionDraft>) => {
    if (!saved || !draft) return false;
    setBusy(true);
    setError("");
    try {
      const patch = settingsPatch(editConnection(draft, fields, saved), saved);
      const next = await send<ClientSettings>(`${http}/api/settings`, "PUT", patch, token);
      const nextDraft = connectionDraft(next);
      setSaved(next);
      setDraft(nextDraft);
      lastCloud.current = uiModeOf(nextDraft) === "cloud_a" ? nextDraft : null;
      lastLocalA.current = uiModeOf(nextDraft) === "local_a" ? nextDraft : null;
      lastLocalKind.current = uiModeOf(nextDraft) === "local_a" && localAKindOf(nextDraft) === "ollama" ? "ollama" : "local_b";
      return true;
    } catch (reason) {
      setError(message(reason));
      return false;
    } finally {
      setBusy(false);
    }
  };

  const next = async (skipCheck = false) => {
    setError("");
    if (step === "model") {
      let found: Partial<ConnectionDraft> = {};
      if (draft && checkable(draft) && !skipCheck) {
        setBusy(true);
        const check = await api.run();
        setBusy(false);
        if (!check?.notice.ok) return;
        found = { model: check.model };
      }
      if (!await save(found)) return;
    }
    if (step === "ready") {
      if (await save({})) shell?.finish(true);
      return;
    }
    setStep(steps[index + 1]);
  };

  const mode = draft ? uiModeOf(draft) : "cloud_a";
  const chooseMode = (nextMode: UiMode) => {
    if (!saved || !draft || nextMode === mode) return;
    if (mode === "cloud_a") lastCloud.current = draft;
    else if (mode === "local_a") lastLocalA.current = draft;
    if (nextMode === "local_b") lastLocalKind.current = "local_b";
    else if (nextMode === "local_a") lastLocalKind.current = "ollama";
    setError("");
    setDraft(applyUiMode(draft, nextMode, saved, {
      ...(lastCloud.current ? { cloud_a: lastCloud.current } : {}),
      ...(lastLocalA.current ? { local_a: lastLocalA.current } : {}),
    }));
  };

  const chooseOllama = () => {
    if (!saved || !draft) return;
    if (mode === "cloud_a") lastCloud.current = draft;
    else if (mode === "local_a") lastLocalA.current = draft;
    lastLocalKind.current = "ollama";
    const ollama = API_SERVICES.find(item => item.id === "ollama")!;
    const changed = changeProfile(draft, null);
    const voicePatch = draft.voice === "off" || draft.voice === "whisper" || draft.voice === "stream"
      ? {} : localAsrFields();
    setError("");
    setDraft(editConnection(draft, {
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
    }, saved));
  };

  const chooseLocalTab = () => {
    if (mode !== "cloud_a") return;
    if (lastLocalKind.current === "ollama") chooseOllama();
    else chooseMode("local_b");
  };

  const editor = saved && draft && {
    saved, draft,
    update: (fields: Partial<ConnectionDraft>) => {
      setError("");
      setDraft(current => current && editConnection(current, fields, saved));
    },
  };

  const api = useApiCheck(http, draft, saved, editor ? editor.update : () => undefined, token);

  return (
    <div className={`welcome ${step}`}>
      <div className="titlebar" />
      <main ref={main}>
        <fieldset disabled={busy}>
          {step === "intro" && <div className="hero">
            <span className="hero-orb"><Orb mood="idle" size={148} /></span>
            <h1>{t("Say it, and your computer does it")}</h1>
            <p className="lead">{t("OpenSkydive looks at your screen, points things out, or clicks and types for you. You can interrupt or stop it at any time.")}</p>
          </div>}
          {step === "access" && access && <AccessStep access={access} refresh={refresh} />}
          {step === "model" && editor && <ModelStep http={http} token={token} editor={editor} mode={mode}
            onChooseMode={chooseMode} onChooseLocalTab={chooseLocalTab} onChooseOllama={chooseOllama}
            protocols={protocols} busy={busy} setBusy={setBusy} api={api} skipCheck={() => void next(true)} />}
          {step === "ready" && editor && <ReadyStep policy={editor.draft.policy} choose={policy => editor.update({ policy })}
            mac={access?.platform === "darwin"} http={http} token={token} saved={editor.saved} />}
        </fieldset>
      </main>
      <footer>
        {error ? <p className="error" role="alert">{error}</p>
          : <span className="progress" role="img" aria-label={t("Step {index} of {steps}", { index: index + 1, steps: steps.length })}>
              {steps.map((name, i) => <i key={name} className={i === index ? "current" : ""} />)}
            </span>}
        {step === "intro" ? <button type="button" className="btn quiet" onClick={() => shell?.startDemo()}>{t("Watch a demo")}</button>
          : <button type="button" className="btn quiet" disabled={busy} onClick={() => { setError(""); setStep(steps[index - 1]); }}>{t("Back")}</button>}
        {step === "model" && <button type="button" className="btn quiet" disabled={busy}
          onClick={() => { if (saved) setDraft(connectionDraft(saved)); setError(""); setStep("ready"); }}>{t("Connect later")}</button>}
        <button type="button" className="btn primary" disabled={busy || (step !== "intro" && step !== "access" && !editor)}
          onClick={() => void next()}>
          {step === "intro" ? t("Set up") : step === "model" ? !draft || !checkable(draft) ? t("Save and continue") : busy ? t("Checking…") : t("Connect and continue") : step === "ready" ? t("Start using OpenSkydive") : t("Continue")}
        </button>
      </footer>
    </div>
  );
}
