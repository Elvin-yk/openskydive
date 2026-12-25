import { useEffect, useState } from "react";
import { daemonHeaders } from "../shared/client";
import { localAsrError } from "../shared/connection";
import { t } from "../shared/i18n";
import type { ClientSettings, LocalAsrStatus } from "../shared/types";

const labels: Record<LocalAsrStatus["state"], string> = {
  disabled: t("Off"), starting: t("Checking the local service"), loading: t("Loading the speech model"), downloading: t("Downloading the speech model"),
  ready: t("Ready"), external: t("Connected to an existing service"), failed: t("Unavailable"), stopping: t("Shutting down"),
};

type Status = LocalAsrStatus & { connection_revision?: number };

export function LocalAsrPanel({ http, token = "", saved, onDownload, compact = false, plain = false }: {
  http: string; token?: string; saved: ClientSettings; onDownload: () => void; compact?: boolean; plain?: boolean;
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
    onDownload();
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

  if (!saved.local_asr) return <p>{t("This version of the local service can't start it automatically. Update and restart.")}</p>;
  if (!active) return <p>{plain
    ? t("Offline voice starts automatically after you save. Audio stays on this computer.")
    : t("After you save, SenseVoice and Silero VAD (CPU) start on this computer and then with every launch. Testing can start them temporarily without opening the microphone.")}</p>;
  if (!status) return <p className="error">{t("Can't read the local ASR status right now.")}</p>;
  if (status.connection_revision != null && status.connection_revision !== saved.connection_revision) {
    return <p>{t("The connection changed. Open Settings again.")}</p>;
  }
  const running = status.state === "ready" || status.state === "external";
  const failed = status.state === "failed";
  const missing = failed && ["models", "download"].includes(status.reason);
  if (plain) {
    return (
      <div className="asr-status plain">
        {running && <p className="ok" role="status">{t("Offline voice is ready. Audio stays on this computer.")}</p>}
        {["starting", "loading", "downloading"].includes(status.state) && <>
          <p role="status">{t("Preparing offline voice…")}</p>
          <progress aria-label={t("Preparing local ASR")} />
        </>}
        {failed && !missing && <p className="error" role="status">{localAsrError(status.reason)}</p>}
        {missing && <>
          <p role="status">{t("Download the offline voice pack once to use voice on this computer.")}</p>
          <button type="button" className="btn" disabled={requesting} onClick={download}>{t("Download voice pack")}</button>
          {error && <p className="error">{error}</p>}
        </>}
      </div>
    );
  }
  return (
    <div className={compact ? "asr-status compact" : "asr-status"}>
      <strong role="status" className={running ? "ok" : failed ? "error" : ""}>{t("Local ASR · {labels}", { labels: labels[status.state] })}</strong>
      {!compact && (status.state === "external" ? <p>{t("Uses a streaming recognizer that was already running. It keeps running after you quit.")}</p> :
        <p>{t("SenseVoice + Silero VAD · CPU · Starts and quits with OpenSkydive. Recognition begins only when the microphone is on.")}</p>)}
      {["starting", "loading", "downloading"].includes(status.state) && <progress aria-label={t("Preparing local ASR")} />}
      {failed && status.reason !== "models" && <p>{localAsrError(status.reason)}</p>}
      {missing && <>
        <p>{t("The speech model has to be downloaded from Hugging Face and GitHub. Only model files are downloaded. No audio is sent.")}</p>
        <button type="button" className="btn" disabled={requesting} onClick={download}>{t("Download and start")}</button>
        {error && <p className="error">{error}</p>}
      </>}
    </div>
  );
}
