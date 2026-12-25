import React, { useState } from "react";
import { daemonHeaders } from "../shared/client";
import {
  activeGateway, API_SERVICES, architectureFor, canShareControls, catalogNotice, checkApi, connectionDraft, draftVoice,
  holo4Crosslink, isFlashEndpoint, isQwen4Profile, isVisualGatewayProfile, LOCAL_ASR, LOCAL_CONTINUOUS, LOCAL_GATEWAY,
  ownApi, savedApiKey, savedSpeechKey, serviceForKey, serviceOf, supportsSharedStt, usesLocalAsr, visualProfileLabel, voiceChoices,
  type ApiService, type ConnectionDraft,
} from "../shared/connection";
import { t } from "../shared/i18n";
import type { ClientSettings, GatewayCapabilities, VoiceInput, VoiceRoute } from "../shared/types";

export type Protocols = Record<string, { label: string; base_url: string; model: string }>;
export type Editor = {
  saved: ClientSettings;
  draft: ConnectionDraft;
  update: (changes: Partial<ConnectionDraft>) => void;
};

// Whisper codes in their own names. Automatic detection covers the rest.
const SPOKEN_LANGUAGES: Record<string, string> = {
  en: "English", zh: "中文", ja: "日本語", ko: "한국어", es: "Español", fr: "Français", de: "Deutsch",
  pt: "Português", it: "Italiano", ru: "Русский", ar: "العربية", hi: "हिन्दी",
};

export const voiceLabels: Record<VoiceRoute, string> = {
  off: t("Keyboard only"),
  shared: t("Transcription from the vision API"),
  whisper: t("Separate Whisper-compatible service"),
  stream: t("Separate streaming ASR · OpenSkydive"),
  gateway: t("Gateway ASR"),
  clip: t("Whole clips to Omni (experimental)"),
  native: t("Native audio"),
  unavailable: t("Choose a voice input again"),
};

export function Toggle({ label, checked, change }: {
  label: string; checked: boolean; change: (value: boolean) => void;
}) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={e => change(e.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

function Secret({ label, value, saved, change }: {
  label: string; value: string; saved: boolean; change: (value: string) => void;
}) {
  return (
    <label className="field">
      <span>{label}{saved && <small>{t("Saved")}</small>}</span>
      <input type="password" autoComplete="new-password" value={value} onChange={e => change(e.target.value)}
        placeholder={saved ? t("Leave blank to keep the saved key") : t("Leave blank if no key is needed")} />
    </label>
  );
}

/** Keeps the last check for as long as it still describes the draft. */
export function useApiCheck(
  http: string, d: ConnectionDraft | null, saved: ClientSettings | null, update: Editor["update"], token = "",
) {
  type Check = Awaited<ReturnType<typeof checkApi>>;
  const [last, setLast] = useState<Check & { sentTo: string; output: string } | null>(null);
  const sentTo = d ? JSON.stringify([d.provider, d.baseUrl.trim(), d.apiKey.trim()]) : "";
  const current = last?.sentTo === sentTo ? last : null;
  const notice = !d || !current ? null
    : current.model === d.model.trim() && current.output === d.output ? current.notice
    : current.catalog && catalogNotice(d, current.catalog);
  const run = async (): Promise<Check | null> => {
    if (!d || !saved) return null;
    let check: Check;
    try {
      check = await checkApi(d, saved, async (path, body) => (await fetch(`${http}/api/${path}`, {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }), body: JSON.stringify(body),
      })).json());
    } catch {
      check = { catalog: null, model: d.model.trim(), notice: { ok: false, text: t("Can't reach the local service.") } };
    }
    setLast({ ...check, sentTo, output: d.output });
    if (check.model !== d.model.trim()) update({ model: check.model });
    return check;
  };
  return { models: current?.catalog?.models ?? [], notice, run, clear: () => setLast(null) };
}

/** Shown after a failure. The log says more than one line on the page can. */
export function LogLink() {
  const open = window.skydiveShell?.openLog;
  return open ? <button type="button" className="link" onClick={open}>{t("Open the log")}</button> : null;
}

export const CHECK_HINT = t("The check sends one built-in picture, never your screen. Your provider may charge a very small amount for it.");

const TYPE_ID = ":type";

function ModelField({ service, draft: d, update, models }: Pick<Editor, "draft" | "update"> & {
  service?: ApiService; models: string[];
}) {
  const [typing, setTyping] = useState(false);
  const suggested = (service?.models ?? []).filter(name => !models.length || models.includes(name));
  if (d.model && !suggested.includes(d.model) && !models.includes(d.model)) suggested.unshift(d.model);
  const others = models.filter(name => !suggested.includes(name));
  const list = suggested.length + others.length > 0;
  const label = t("Vision model");
  if (typing || !list) {
    return (
      <div className="field">
        <div className="row"><label htmlFor="model-id">{label}</label>
          {list && <button type="button" className="link" onClick={() => {
            setTyping(false);
            if (!d.model.trim()) update({ model: suggested[0] || others[0] });
          }}>{t("Choose from the list")}</button>}</div>
        <input id="model-id" value={d.model} spellCheck={false} onChange={e => update({ model: e.target.value })}
          placeholder={t("ID of a model that accepts screenshots")} />
      </div>
    );
  }
  return (
    <div className="field">
      <label htmlFor="model-id">{label}</label>
      <select id="model-id" value={d.model} onChange={e => e.target.value === TYPE_ID ? setTyping(true) : update({ model: e.target.value })}>
        {!d.model && <option value="" disabled>{t("Choose a model")}</option>}
        {suggested.map(name => <option key={name} value={name}>{name}</option>)}
        {others.length > 0 && <optgroup label={t("Everything on this account")}>
          {others.map(name => <option key={name} value={name}>{name}</option>)}
        </optgroup>}
        <option value={TYPE_ID}>{t("Enter another model ID…")}</option>
      </select>
    </div>
  );
}

export function ApiFields({ saved, draft: d, update, protocols, models }: Editor & {
  protocols: Protocols; models: string[];
}) {
  const [custom, setCustom] = useState(false);
  const [recognized, setRecognized] = useState("");
  const service = custom ? undefined : serviceOf(d);
  const special = ["codex", "mock"].includes(d.provider);
  const select = (provider: string, next?: ApiService, apiKey = "") => {
    const same = provider === saved.provider && (!next || serviceOf({ provider, baseUrl: saved.effective_base_url || "" }) === next);
    const prior = same ? connectionDraft(saved) : undefined;
    setCustom(false);
    update({
      provider, apiKey,
      baseUrl: prior?.baseUrl || next?.url || "",
      model: prior?.model || next?.models[0] || "",
      output: prior?.output || next?.output || "tools",
      codexFast: prior?.codexFast === true,
      voice: !supportsSharedStt(provider) && d.voice === "shared" ? "off" : d.voice,
      tier: prior?.tier || "L3",
    });
  };
  const pick = (action: () => void) => () => { setRecognized(""); action(); };
  const changeKey = (value: string) => {
    const owner = service && serviceForKey(value);
    if (owner && owner !== service) {
      setRecognized(owner.name);
      select(owner.provider, owner, value);
    } else update({ apiKey: value });
  };
  const keyPage = window.skydiveShell?.openKeyPage;
  return (
    <>
      <div className="field">
        <div className="row"><span id="service-label">{t("Which service do you use?")}</span>
          {saved.gateway_url && d.provider && <button type="button" className="link" onClick={pick(() => update({ provider: "", apiKey: "" }))}>
            {t("Restore the last direct connection")}</button>}</div>
        <div className="shortcuts" role="group" aria-labelledby="service-label">
          {API_SERVICES.filter(item => protocols[item.provider]).map(item =>
            <button key={item.id} type="button" aria-pressed={item === service} onClick={pick(() => { if (item !== service) select(item.provider, item); })}>
              {item.name}</button>)}
          {protocols.codex && <button type="button" aria-pressed={d.provider === "codex"} onClick={pick(() => select("codex"))}>{t("Codex CLI · Experimental")}</button>}
          {protocols.mock && <button type="button" aria-pressed={d.provider === "mock"} onClick={pick(() => select("mock"))}>{t("Scripted demo")}</button>}
          <button type="button" aria-pressed={!!d.provider && !service && !special} onClick={pick(() => {
            if (!d.provider || service || special) update({ provider: "openai", apiKey: "", output: "tools", tier: "L3", ...ownApi(saved) });
            setCustom(true);
          })}>{t("Other")}</button>
        </div>
      </div>
      {!d.provider ? <p>{t("Gateway mode hides the last direct address. Choose a service to set it up again here.")}</p>
        : d.provider === "codex" ? <>
          <p>{t("Experimental. Uses the account signed in to the Codex CLI on this computer. Screenshots and instructions go to OpenAI. Run codex login status to check the sign-in.")}</p>
          <label className="field">
            {t("Model ID (optional)")}
            <input value={d.model} spellCheck={false} onChange={e => update({ model: e.target.value })}
              placeholder={d.codexFast ? "gpt-6.3-astra" : t("Use the Codex default model")} />
          </label>
          <Toggle label={t("Request Fast priority service")} checked={d.codexFast} change={codexFast => update({ codexFast })} />
          <p>{t("Fast can use more of your allowance. Requests stop if the account or model doesn't support it. Voice needs its own transcription service.")}</p>
        </> : d.provider === "mock" ? <p>{t("Runs a scripted demo on the virtual desktop only. No key needed.")}</p> : <>
          {!service && <div className="fields">
            <label className="field">
              {t("API protocol")}
              <select value={d.provider} onChange={e => { setCustom(true); update({ provider: e.target.value, apiKey: "", output: "tools",
                voice: !supportsSharedStt(e.target.value) && d.voice === "shared" ? "off" : d.voice }); }}>
                {Object.entries(protocols).filter(([id]) => !["codex", "mock"].includes(id)).map(([id, p]) => <option key={id} value={id}>{p.label}</option>)}
              </select>
            </label>
            <label className="field">
              {t("API address")}
              <input type="text" spellCheck={false} value={d.baseUrl} placeholder={protocols[d.provider]?.base_url}
                onChange={e => { setCustom(true); update({ baseUrl: e.target.value, apiKey: "", tier: "L3" }); }} />
            </label>
          </div>}
          {service?.intl && <label className="field">
            {t("Account region")}
            <select value={d.baseUrl.trim().replace(/\/+$/, "")} onChange={e => update({ baseUrl: e.target.value, apiKey: "" })}>
              <option value={service.url}>{t("Mainland China")}</option>
              <option value={service.intl}>{t("International")}</option>
            </select>
          </label>}
          {service?.local ? <p>{t("Runs on this computer and needs no key. Install Ollama, then run “ollama pull {model}”.", { model: service.models[0] })}{" "}
            {keyPage && <button type="button" className="link" onClick={() => keyPage(service.id)}>{t("Get Ollama ↗")}</button>}</p>
            : <div className="field">
              <div className="row"><label htmlFor="api-key">{t("API key")}{savedApiKey(d, saved) && <small>{t("Saved")}</small>}</label>
                {service && keyPage && <button type="button" className="link"
                  onClick={() => keyPage(d.baseUrl.trim().startsWith(service.intl || "-") ? `${service.id}-intl` : service.id)}>{t("Get a key ↗")}</button>}</div>
              <input id="api-key" type="password" autoComplete="new-password" value={d.apiKey} onChange={e => changeKey(e.target.value)}
                placeholder={savedApiKey(d, saved) ? t("Leave blank to keep the saved key") : service ? t("Paste your key here") : t("Leave blank if no key is needed")} />
              {recognized && recognized === service?.name ? <small role="status">{t("This is a {service} key, so {service} is now selected.", { service: recognized })}</small>
                : service && <small>{t("Saved on this computer and sent only to {service}.", { service: service.name })}</small>}
            </div>}
          <ModelField key={`${d.provider} ${service?.id}`} service={service} draft={d} update={update} models={models} />
          {["openai", "deepseek"].includes(d.provider) && <details open={d.output === "flash" || d.hdPoints}>
            <summary>{t("Output and compatibility · {value}", { value: d.output === "tools" ? t("Tool calls") : d.output })}</summary>
            <div className="stack">
              {isFlashEndpoint(d) && d.output !== "flash" && <div className="shortcuts">
                <button type="button" onClick={() => update({ model: "deepseek-flash", output: "flash" })}>
                  {d.model.trim() === "deepseek-flash" ? t("Turn on Flash computer use (experimental)") : t("Switch to deepseek-flash · Computer use (experimental)")}
                </button>
              </div>}
              <label className="field">
                {t("Action output")}
                <select value={d.output} onChange={e => update({ output: e.target.value })}>
                  <option value="tools">{t("Prefer tool calls · Normalized 0–1000")}</option>
                  <option value="compact">{t("Compact fast-action · Screenshot pixels")}</option>
                  <option value="normalized">{t("JSON · Normalized 0–1000")}</option>
                  {isFlashEndpoint(d) && d.model.trim() === "deepseek-flash" &&
                    <option value="flash">{t("Flash computer use · Experimental")}</option>}
                  <option value="pixel">{t("JSON · Screenshot pixels")}</option>
                  <option value="norm1000">{t("JSON Schema · Normalized 0–1000")}</option>
                </select>
                {d.output === "compact" && <small>{t("One compact command per turn at 1920×1080 pixels. Lowest latency and best accuracy for DeepSeek Flash.")}</small>}
                {d.output === "tools" && isFlashEndpoint(d) && d.model.trim() === "deepseek-flash" &&
                  <small>{t("Using standard tool calls. Choose “Flash computer use” for cropping on demand and selective precise targeting.")}</small>}
                {d.output === "norm1000" && <small>{t("One action per turn. The service must support JSON Schema. It stops on failure.")}</small>}
                {d.output === "normalized" && <small>{t("One action per turn. Needs a vision model that supports JSON Object. Works with DeepSeek Flash.")}</small>}
              </label>
              {d.output === "flash" && isFlashEndpoint(d) && <label className="field">
                {t("Flash thinking")}
                <select value={d.flashThinking} onChange={e => update({ flashThinking: e.target.value as ConnectionDraft["flashThinking"] })}>
                  <option value="auto">{t("Auto · Light thinking for hard tasks or unexpected results")}</option>
                  <option value="off">{t("Off · Fastest response")}</option>
                  <option value="low">{t("Light thinking on every step")}</option>
                </select>
                <small>{t("Connects only to the vision API above, with one action per request. Sends the full screen, a window or a crop depending on the task. Thinking can add time and cost.")}</small>
                {!d.visionOnly && saved.windows_uia && <small>{t("To use control numbers, save the connection first, then turn on control assistance and control summary sharing.")}</small>}
              </label>}
              {!["pixel", "flash", "compact"].includes(d.output) && <>
                <Toggle label={t("High-resolution single-target marking")} checked={d.hdPoints} change={hdPoints => update({ hdPoints })} />
                <small>{t("Only for marking one target on the real desktop. Sends the current screenshot, up to 1920 pixels wide, to the vision API above. Can add time and cost.")}</small>
              </>}
            </div>
          </details>}
          {saved.l2_base_url && d.output !== "flash" && <label className="field">
            {t("Existing tier setup")}
            <select value={d.tier} onChange={e => update({ tier: e.target.value })}>
              <option value="L3">{t("Use only the vision API above")}</option>
              <option value="L1">{t("Use only the configured local L2 to act")}</option>
              {["auto", "L2"].map(id => <option key={id} value={id}>{t("Compatible {id} · May fall back to the main vision API", { id })}</option>)}
            </select>
            <small>L2 · {saved.l2_base_url}</small>
            {saved.skip_duplicate_l2 && d.tier === "auto" &&
              <small>{t("The saved L2 has the same address and model as the vision API and no key of its own. Auto mode skips the duplicate request.")}</small>}
          </label>}
        </>}
    </>
  );
}

export function GatewayFields({ saved, draft, update }: Editor) {
  const live = architectureFor(draft.profile) === "B";
  const visual = isVisualGatewayProfile(draft.profile);
  const label = visualProfileLabel(draft.profile);
  const gw = activeGateway(draft);
  const change = (url: string, token: string) => update(live ? { live: { url, token } } : { gateway: { url, token } });
  return (
    <>
      <div className="field">
        <div className="row"><label htmlFor="gw-url">{visual ? t("{label} gateway address", { label }) : draft.profile === "continuous" ? t("Inference gateway address") : live ? t("Realtime gateway address") : t("Gateway address")}</label>
          <button className="link" type="button" onClick={() => change(draft.profile === "continuous" ? LOCAL_CONTINUOUS : LOCAL_GATEWAY, "")}>{t("Use this computer")}</button></div>
        <input id="gw-url" value={gw.url} spellCheck={false} onChange={e => change(e.target.value, "")}
          placeholder={draft.profile === "continuous" ? LOCAL_CONTINUOUS : t("127.0.0.1:8780 or wss://team.example.com")} />
      </div>
      <Secret label={t("Gateway token")} value={gw.token} saved={gw.url.trim() === saved.gateway_url && saved.has_gateway_token}
        change={token => change(gw.url, token)} />
      <p>{visual ? t("Enter the {label}-35B-A3B gateway address. The gateway negotiates compact_v2 output, action chunks and confidence under protocol v2. Anything it does not declare stays off.", { label })
        : draft.profile === "continuous" ? t("While the microphone is on, the desktop is streamed to this gateway, including before you speak and between tasks. Turn off the microphone or use emergency stop to end the stream. With keyboard input only, it streams during tasks.")
        : live ? t("The server needs OpenAI Realtime or Gemini Live. The first audio still starts with a task, and inference during a sentence is not verified yet.")
        : t("Enter the OpenSkydive gateway address. The gateway sets the model, Compact or JSON output, and caching.")}</p>
    </>
  );
}

export function VoiceFields({ draft: d, saved, update, capabilities }: Editor & { capabilities?: GatewayCapabilities | null }) {
  const voice = draftVoice(d, saved, capabilities);
  const visual = isVisualGatewayProfile(d.profile);
  const crosslink = visual && holo4Crosslink(capabilities);
  const choices = voiceChoices(d.profile, d.provider, capabilities);
  const transcribes = ["shared", "whisper", "gateway", "stream"].includes(voice);
  const streaming = voice === "stream" || (d.profile === "continuous" && voice === "gateway");
  const local = usesLocalAsr(d, saved);
  const legacy = d.voice === "auto" && ["local-realtime", "realtime"].includes(d.profile || "") && voice === "gateway";
  return (
    <>
      {visual && (crosslink ? <>
        <Toggle label={t("CrossLink native audio (declared by the gateway)")} checked={voice === "native"}
          change={enabled => update({ voice: enabled ? "native" : (d.sttUrl.trim() ? "stream" : "gateway") })} />
        <p>{t("The gateway declares native audio. Speech goes straight to its CrossLink input without transcription. After saving, the session still has to negotiate audio/incremental_audio.")}</p>
      </> : <p>{capabilities ? t("The gateway does not declare CrossLink native audio. Voice input uses external STT (gateway ASR, separate streaming ASR or Whisper).")
        : t("The gateway hasn't been checked yet. Test it to confirm CrossLink native audio. Until then, voice uses external STT (gateway ASR, separate streaming ASR or Whisper).")}</p>)}
      {d.profile !== "native-realtime" &&
        <div className="field">
          <div className="row">
            <label htmlFor="voice-input">{t("Voice input")}</label>
            <button type="button" className="link"
              onClick={() => update({ voice: "stream", sttUrl: LOCAL_ASR, sttKey: "", clearSttKey: true })}>{t("Use local ASR")}</button>
          </div>
          <select id="voice-input" value={voice} onChange={e => update({ voice: e.target.value as VoiceInput })}>
            {voice === "unavailable" && <option value="unavailable" disabled>{voiceLabels.unavailable}</option>}
            {voice === "native" && !choices.includes("native") &&
              <option value="native" disabled>{t("Native audio · CrossLink not declared by the gateway")}</option>}
            {choices.map(id => id !== "auto" &&
              <option value={id} key={id}>{voiceLabels[id]}</option>)}
          </select>
        </div>}
      {visual && voice === "native" && !crosslink &&
        <p className="error" role="alert">{t("The gateway hasn't confirmed CrossLink native audio. The session may reject it after you save. Test the gateway first or choose external STT.")}</p>}
      {voice === "native" && <p>{visual ? t("Speech goes straight to the gateway's CrossLink native audio input without transcription. Keyboard instructions still work.") : t("Speech goes straight to the model behind the gateway above without transcription. Keyboard instructions still work.")}</p>}
      {d.profile === "continuous" && voice === "native" &&
        <p>{t("Voice instructions can last up to 15 seconds. On the real desktop every input needs confirmation, so start with Guide only.")}</p>}
      {voice === "off" && <p>{t("The microphone is off. Your transcription setup is kept.")}</p>}
      {voice === "clip" && <p>{t("Uploads each recording after you finish a sentence, up to 6 seconds. Needs a model that accepts audio. Type corrections while a task runs.")}</p>}
      {streaming && <p>{t("Speech goes only to the selected streaming recognizer. The final text then goes to the vision model. Recording stops if the recognizer is unavailable.")}</p>}
      {voice === "gateway" && !streaming && <p>{legacy ? t("In compatibility mode, raw audio is used when the gateway explicitly turns transcription off.") :
        t("Uses the gateway's streaming recognition when available, otherwise transcribes sentence by sentence on the same gateway. The server chooses the recognition model.")}</p>}
      {voice === "shared" && <p>{t("The same address must support audio transcription. If the service only accepts images, choose a separate transcription service.")}</p>}
      {(voice === "whisper" || voice === "stream") && <>
        <div className="field">
          <label htmlFor="asr-url">{t("Separate transcription address")}</label>
          <input id="asr-url" value={d.sttUrl} spellCheck={false}
            placeholder={voice === "stream" ? LOCAL_ASR : t("For example http://127.0.0.1:8178/v1")}
            onChange={e => update({ voice, sttUrl: e.target.value, sttKey: "" })} />
        </div>
        <Secret label={t("Transcription API key")} value={d.sttKey} saved={savedSpeechKey(d, saved) && !(local && d.clearSttKey)}
          change={sttKey => update({ sttKey })} />
        {local && d.clearSttKey && savedSpeechKey(d, saved) && <p>{t("Saving with local ASR clears the transcription key for this address.")}</p>}
        {voice === "stream" && !local && d.sttUrl.trim().replace(/\/+$/, "") === LOCAL_ASR &&
          <p>{t("A key is set, so this only connects to an existing service. Choose “Use local ASR” to clear the key and start it automatically.")}</p>}
      </>}
      {transcribes && <>
        {!streaming && <div className={voice === "gateway" ? "" : "fields"}>
          {voice !== "gateway" && <label className="field">
            {t("Transcription model")}
            <input list="stt-list" value={d.sttModel} onChange={e => update({ sttModel: e.target.value })} />
            <datalist id="stt-list">{["whisper-1", "gpt-transcribe", "gpt-4o-mini-transcribe", "whisper-large-v3-turbo", "FunAudioLLM/SenseVoiceSmall"]
              .map(model => <option key={model} value={model} />)}</datalist>
          </label>}
          <label className="field">
            {t("Spoken language")}
            <select value={d.language} onChange={e => update({ language: e.target.value })}>
              <option value="">{t("Detect automatically")}</option>
              {Object.entries(SPOKEN_LANGUAGES).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
              {d.language && !(d.language in SPOKEN_LANGUAGES) && <option value={d.language}>{d.language}</option>}
            </select>
          </label>
        </div>}
        <Toggle label={t("Send automatically when the transcript is final")} checked={d.autoSend} change={autoSend => update({ autoSend })} />
      </>}
      <Toggle label={t("Read questions and results aloud")} checked={d.tts} change={tts => update({ tts })} />
    </>
  );
}

export function Destinations({ draft: d, saved }: Editor) {
  const voice = draftVoice(d, saved);
  const gw = activeGateway(d);
  const visual = isVisualGatewayProfile(d.profile);
  const label = visualProfileLabel(d.profile);
  const qwen4 = isQwen4Profile(d.profile);
  const codex = d.profile === null && d.provider === "codex";
  const target = d.profile !== null ? (gw.url.trim() || t("Gateway address needed"))
    : codex ? "Codex CLI → OpenAI" : d.provider === "mock" ? t("Virtual script") : d.baseUrl.trim() || t("Last direct setup");
  const local = !codex && d.profile === null && d.provider !== "mock" && d.tier !== "L3" && saved.l2_base_url;
  const screenTarget = local ? d.tier === "L1" ? local : t("{local} or {target}", { local, target }) : target;
  const monitor = d.profile === null ? (d.provider === "mock" ? "" : target) : saved.gateway_monitor_origin;
  const frameWidth = d.frameWidth === "1280" ? "720p · 1280px" : d.frameWidth === "1920" ? "1080p · 1920px" : t("Auto · Follow the gateway limit");
  const audioTarget = voice === "off" ? t("Off") : voice === "whisper" || voice === "stream" ? d.sttUrl.trim() || t("Transcription address needed")
    : voice === "shared" ? t("Same vision API") : voice === "clip" ? t("Whole clips → gateway")
    : voice === "native" ? (visual ? t("CrossLink native audio → gateway") : t("Raw audio → gateway"))
    : voice === "gateway" ? t("Gateway ASR") : t("Not set up");
  return (
    <section className="destinations" aria-live="polite">
      <h3>{t("Where your data goes")}</h3>
      <dl>
        <dt>{t("Screenshots and instructions")}</dt><dd>{screenTarget}
          {d.output === "flash" && isFlashEndpoint(d) && (d.visionOnly ? t(" · Full screen") : t(" · Full screen or crop"))}</dd>
        {visual && <><dt>{t("{label} screen", { label })}</dt><dd>{t("{frameWidth} · The negotiated gateway limit applies first", { frameWidth })}</dd>
          <dt>{t("Preset output")}</dt><dd>{t("compact_v2 · Up to 3 actions per chunk · Response confidence 0–100{value}", { value: qwen4 ? t(" · Thinking off by default") : "" })}</dd></>}
        {saved.windows_uia && typeof saved.share_controls === "boolean" &&
          <><dt>{t("Control summary")}</dt><dd>{d.shareControls && canShareControls(d, saved) ? screenTarget : t("Not shared")}</dd></>}
        <dt>{t("Microphone")}</dt><dd>{audioTarget}</dd>
        {!codex && d.holoEnabled && <><dt>{t("Targeting screenshots")}</dt><dd>{t("Holo 3.1 on this computer · Only when precise targeting is needed")}</dd></>}
        {!codex && !d.holoEnabled && saved.grounder_base_url && saved.grounder_model &&
          !saved.grounder_base_url.startsWith("local://") && <>
            <dt>{t("Targeting screenshots")}</dt><dd>{saved.grounder_base_url}</dd>
          </>}
        {d.monitor && monitor && (d.profile !== null || local) && <>
          <dt>{t("Text review")}</dt><dd>{monitor}</dd>
        </>}
      </dl>
      {d.profile !== null && <p>{t("The gateway may call outside services. Ask whoever runs it where data really goes.")}</p>}
    </section>
  );
}
