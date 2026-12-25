import React, { useRef, useState } from "react";
import { daemonHeaders } from "../shared/client";
import { listOf, t } from "../shared/i18n";
import type { ClientSettings } from "../shared/types";
import { voiceLabels } from "./ConnectionForm";

type Destination = NonNullable<ClientSettings["connection"]> & {
  url: string; model: string; service: string; controls_shared: boolean; has_key: boolean;
};
type Preview = {
  token: string; before: Destination; after: Destination; cleared: string[]; backup: string;
};

const credential: Record<string, string> = {
  api_key: t("vision API key"), api_key_env: t("key variable binding"), stt_api_key: t("transcription key"), gateway_token: t("gateway token"),
};

function address(value: unknown) {
  if (typeof value !== "string" || /[@?#\\\s\u0000-\u001f]/u.test(value)) {
    throw new Error(t("Check the service address. Remove embedded credentials, spaces, query parameters and fragments."));
  }
  return value;
}

async function readRoute(file: File) {
  if (file.size > 1024 * 1024) throw new Error(t("Choose a config.json of 1 MB or less."));
  let config;
  try {
    config = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()));
  } catch {
    throw new Error(t("Couldn't read the file. Choose a UTF-8 JSON configuration."));
  }
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new Error(t("No connection settings found."));
  // Only primitives from the active route can leave this renderer. Never send the file itself.
  if ("gateway_url" in config && address(config.gateway_url)) {
    const { gateway_url, gateway_profile = "auto", realtime = false } = config;
    if (gateway_profile === "native-realtime") throw new Error(t("This configuration needs voice. Set it up by hand under Continuous session."));
    if (typeof gateway_profile !== "string" || typeof realtime !== "boolean") throw new Error(t("The gateway settings have the wrong format."));
    return { gateway_url, gateway_profile, realtime };
  }
  const { provider, model = "", base_url } = config;
  if (typeof provider !== "string" || !provider || typeof model !== "string" || typeof base_url !== "string") {
    throw new Error(t("The direct service or API address is missing. Set it up by hand."));
  }
  return { provider, model, base_url: address(base_url) };
}

function DestinationCard({ title, route, saved }: { title: string; route: Destination; saved: ClientSettings }) {
  const gateway = route.transport === "gateway";
  const codex = !gateway && route.service === "codex";
  const tier = !gateway && !codex && route.service !== "mock" && saved.tier_mode !== "L3" && saved.l2_base_url;
  const monitor = saved.monitor === "auto" && (gateway ? saved.gateway_monitor_origin : tier && route.url);
  return <article>
    <h3>{title}</h3>
    <div>{route.architecture} · {route.transport === "gateway" ? t("Gateway") : t("Direct")} · {route.service}</div>
    {route.url && <div>{route.url}</div>}
    {codex && <div>Codex CLI → OpenAI</div>}
    {route.model && <div>{route.model}</div>}
    {tier && <p>{saved.tier_mode === "L1" ? t("Screenshots go only to") : t("Screenshots may also go to")} {tier}</p>}
    {monitor && <p>{t("Text review · {monitor}", { monitor })}</p>}
    {!codex && saved.grounder_base_url && saved.grounder_model &&
      <p>{t("Targeting screenshots · {value}", { value: saved.grounder_base_url === "local://holo" ? t("Holo 3.1 on this computer") : saved.grounder_base_url })}</p>}
    <p>{voiceLabels[route.voice]}</p>
    <p>{route.controls_shared ? t("Control hints shared") : t("Control hints not shared")} · {route.has_key ? t("Key linked") : t("No key linked")}</p>
  </article>;
}

export function SettingsImport({ http, token = "", saved, dirty, onApplied }: {
  http: string; token?: string; saved: ClientSettings; dirty: boolean; onApplied: (next: ClientSettings) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState("");
  if (!saved.persist_settings || typeof saved.connection_revision !== "number"
      || !["127.0.0.1", "localhost", "[::1]"].includes(new URL(http).hostname)) return null;

  async function request(selected?: File) {
    if (busy || (!selected && !preview)) return;
    setBusy(true);
    setError("");
    try {
      const body = selected ? { route: await readRoute(selected) } : { approve: preview!.token };
      const response = await fetch(http + "/api/settings/import", {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }), redirect: "error",
        body: JSON.stringify({ ...body, connection_revision: saved.connection_revision }),
      });
      if (response.status === 409) throw new Error(t("Stop the task and voice, open Settings again and preview once more."));
      if (!response.ok) throw new Error(response.status === 400
        ? t("Nothing to import. The connection may already match or be unsupported.") : t("Import failed. Check that the local configuration folder is writable."));
      const result = await response.json();
      if (selected) setPreview(result);
      else {
        dialog.current?.close();
        onApplied(result);
      }
    } catch (err) {
      setPreview(null);
      setError(err instanceof Error ? err.message : t("Couldn't process this configuration."));
    } finally {
      setBusy(false);
    }
  }

  return <>
    <button type="button" className="link" disabled={dirty} title={dirty ? t("Save or discard your changes first") : ""}
      onClick={() => dialog.current?.showModal()}>{t("Import an old connection")}</button>
    <dialog ref={dialog} className="import" aria-labelledby="import-title"
      onCancel={event => { if (busy) event.preventDefault(); }}
      onClose={() => { setPreview(null); setError(""); }}>
      <h2 id="import-title">{t("Import an old connection")}</h2>
      <p>{t("Choose an old config.json. Only the address, protocol and model of the current service are read. Keys, permissions, recording and voice settings are not imported.")}</p>
      <input ref={file} type="file" hidden accept=".json,application/json" aria-label={t("Choose an old configuration")}
        onChange={event => {
          const selected = event.target.files?.[0];
          event.target.value = "";
          if (selected) void request(selected);
        }} />
      {preview && <>
        <div className="fields">
          <DestinationCard title={t("Current connection")} route={preview.before} saved={saved} />
          <DestinationCard title={t("After import")} route={preview.after} saved={saved} />
        </div>
        {preview.cleared.length > 0 &&
          <p className="error">{t("This clears the {cleared}. Enter them again if you need them.", { cleared: listOf(preview.cleared.map(key => credential[key])) })}</p>}
        <p>{t("Check where the screen will be sent. After import, input is keyboard only, and you need to choose voice again.")}</p>
        <p>{t("Confirming overwrites {backup} in the same folder. It may contain your old keys, so don't share it. To restore, quit the local service and replace config.json with that file.", { backup: preview.backup })}</p>
      </>}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="row">
        <button type="button" className="btn" disabled={busy} onClick={() => dialog.current?.close()}>{t("Cancel")}</button>
        {preview
          ? <button type="button" className="btn primary" disabled={busy} onClick={() => void request()}>{t("Back up and import")}</button>
          : <button type="button" className="btn primary" disabled={busy} onClick={() => file.current?.click()}>{t("Choose a file and preview")}</button>}
      </div>
    </dialog>
  </>;
}
