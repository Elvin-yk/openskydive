import { useEffect, useRef, useState } from "react";
import { daemonHeaders } from "../shared/client";
import { localAsrError } from "../shared/connection";
import { t } from "../shared/i18n";
import type { ClientSettings, LocalAsrStatus } from "../shared/types";

type Status = LocalAsrStatus & { connection_revision?: number };

/** `autoDownload` is for someone who just saved after reading that offline voice needs a download. */
export function LocalAsrPanel({ http, token = "", saved, autoDownload = false }: {
  http: string; token?: string; saved: ClientSettings; autoDownload?: boolean;
}) {
  const [status, setStatus] = useState<Status | undefined>(saved.local_asr);
  const [requesting, setRequesting] = useState(false);
  const [error, setError] = useState("");
  const url = http + "/api/audio/stream/local";
  const active = saved.local_asr?.enabled;
  useEffect(() => {
    if (!active || requesting) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!document.hidden) {
        try {
          const response = await fetch(url, { signal: controller.signal, cache: "no-store", headers: daemonHeaders(token) });
          if (!response.ok) throw new Error();
          const data: Status = await response.json();
          if (!controller.signal.aborted) setStatus(data);
        } catch {
          if (!controller.signal.aborted) setStatus(undefined);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [url, token, active, requesting]);

  async function download() {
    setRequesting(true);
    setError("");
    try {
      const response = await fetch(url, {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }),
        body: JSON.stringify({ action: "download", connection_revision: saved.connection_revision }),
      });
      if (!response.ok) throw new Error();
      setStatus(await response.json());
    } catch {
      setError(t("Couldn't start the download. Check the saved setup and test again."));
    } finally {
      setRequesting(false);
    }
  }

  const failed = status?.state === "failed";
  const wanted = autoDownload && failed && status.reason === "models";
  const started = useRef(false);
  useEffect(() => {
    if (!wanted || started.current) return;
    started.current = true;
    void download();
  });

  if (!saved.local_asr) return <p>{t("This version of the local service can't start it automatically. Update and restart.")}</p>;
  if (!active) return <p>{t("The first time, saving downloads a voice pack of about 240 MB. Audio stays on this computer.")}</p>;
  if (!status) return <p className="error">{t("Can't read the offline voice status right now.")}</p>;
  if (status.connection_revision != null && status.connection_revision !== saved.connection_revision) {
    return <p>{t("The connection changed. Open Settings again.")}</p>;
  }
  const missing = failed && ["models", "download"].includes(status.reason);
  const working = requesting || (wanted && !error) || ["starting", "loading", "downloading"].includes(status.state);
  return (
    <div className="asr-status">
      {["ready", "external"].includes(status.state) && <p className="ok" role="status">{t("Offline voice is ready. Audio stays on this computer.")}</p>}
      {working ? <>
        <p role="status">{status.state === "downloading" ? t("Downloading the voice pack. You can close this window.") : t("Preparing offline voice…")}</p>
        <progress aria-label={t("Preparing offline voice…")} />
      </> : failed && <>
        {status.reason !== "models" && <p className="error" role="status">{localAsrError(status.reason)}</p>}
        {missing && <>
          <p>{t("Voice needs a one-time download of about 240 MB.")}</p>
          <button type="button" className="btn" onClick={download}>{t("Download voice pack")}</button>
          {error && <p className="error">{error}</p>}
        </>}
      </>}
    </div>
  );
}
