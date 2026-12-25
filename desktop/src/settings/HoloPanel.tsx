import { useState } from "react";
import { daemonHeaders } from "../shared/client";
import { holoFailure, holoLabels, holoReasons, holoStages, useHoloWorker } from "../shared/holo";
import { t } from "../shared/i18n";
import { Toggle, type Editor } from "./ConnectionForm";

type Command = "load" | "restart" | "unload";

function HoloStatus({ http, token, revision, dirty, manual }: { http: string; token: string; revision?: number; dirty: boolean; manual: boolean }) {
  const [command, setCommand] = useState<Command | null>(null);
  const [worker, setWorker] = useHoloWorker(http, !!command, token);
  const [error, setError] = useState("");

  async function run(action: Command) {
    setCommand(action);
    setError("");
    try {
      const response = await fetch(http + "/api/holo", {
        method: "POST", headers: daemonHeaders(token, { "Content-Type": "application/json" }),
        body: JSON.stringify({ action, connection_revision: revision }),
      });
      if (!response.ok) throw new Error(response.status === 409 ? t("Stop the task and open Settings again.") : t("That didn't work. Check the local service."));
      setWorker(await response.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : t("Can't reach the service on this computer."));
    } finally {
      setCommand(null);
    }
  }

  if (!worker) return <p>{t("Connecting to the local targeting service…")}</p>;
  if (worker.connection_revision !== revision) return <p>{t("The connection changed. Open Settings again.")}</p>;
  const state = worker.state;
  const note = manual && worker.reason === "idle" ? t("Released after being idle. Choose Load to use it again.") :
    state === "failed" ? holoFailure(worker) : holoStages[worker.stage || ""] || holoReasons[worker.reason || ""];
  const stopped = state === "unloaded" || state === "failed";
  return (
    <div className="holo-status">
      <div className="row">
        <strong className={state === "ready" ? "ok" : state === "failed" ? "error" : ""} role="status">
          {holoLabels[state]}{worker.precision && " · " + worker.precision.toUpperCase()}
        </strong>
        {worker.load_ms != null && <small>{t("Loaded in {load_ms} s", { load_ms: (worker.load_ms / 1000).toFixed(1) })}</small>}
        {worker.last_ms != null && <small>{t("Last run {last_ms} ms", { last_ms: worker.last_ms })}</small>}
      </div>
      {note && <p>{note}</p>}
      {worker.recovery_attempted && <small>{state === "ready" || state === "busy" ? t("Recovered from an unexpected exit.") :
        state === "failed" ? t("Still failing after an automatic restart. No more retries.") : t("Trying to recover the process.")}</small>}
      {(state === "ready" || state === "busy") && worker.completed != null &&
        <small>{worker.completed ? t("This process has completed {completed} targeting requests and returned {points} candidate points.", { completed: worker.completed, points: worker.points || 0 }) :
          t("The model is loaded but hasn't targeted anything yet. Keyboard actions and bound controls don't need Holo.")}</small>}
      {state === "loading" && <progress aria-label={t("Loading Holo")} />}
      {worker.allocated_mib != null && worker.total_mib != null && <>
        <progress aria-label={t("Share of GPU memory used by the model")} max={worker.total_mib} value={worker.allocated_mib} />
        <small>{t("Model {allocated_mib} MiB · Reserved {reserved_mib} MiB · GPU total {total_mib} MiB", { allocated_mib: worker.allocated_mib, reserved_mib: worker.reserved_mib, total_mib: worker.total_mib })}</small>
      </>}
      {dirty ? <p>{t("Save or discard your changes to manage the process.")}</p> : worker.active ? <p>{t("Stop the task before managing the process.")}</p> :
        state !== "disabled" && state !== "unloading" && (
          <div className="test">
            <button type="button" className="btn" disabled={!!command} onClick={() => run(stopped ? "load" : "restart")}>
              {stopped ? t("Load") : t("Restart")}
            </button>
            {!stopped && <button type="button" className="btn subtle" disabled={!!command} onClick={() => run("unload")}>
              {state === "loading" ? t("Stop loading") : t("Unload and free GPU memory")}
            </button>}
          </div>
        )}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}

export function HoloPanel({ saved, draft: d, update, http, token = "", dirty }: Editor & { http: string; token?: string; dirty: boolean }) {
  const local = saved.grounder_base_url?.replace(/\/+$/, "") === "local://holo";
  return (
    <section>
      <div className="row">
        <h3>{t("Local precise targeting · Holo 3.1")}</h3>
        <Toggle label={t("Turn on Holo 3.1")} checked={d.holoEnabled} change={holoEnabled => update({ holoEnabled })} />
      </div>
      {d.holoEnabled && <>
        {local && saved.grounder_model && <HoloStatus http={http} token={token} revision={saved.connection_revision} dirty={dirty}
          manual={saved.holo_load === "manual"} />}
        <p>{t("Runs the Holo 3.1 4B precise targeting model on this computer in its own process. It is separate from the Holo4-35B-A3B gateway preset. Until it is ready, the main model and any local checks you turned on keep working. {output}", { output: d.output === "flash" && d.profile === null &&
          t("Flash computer use calls Holo only when the model asks for precise targeting.") })}</p>
        {!local && saved.grounder_base_url && <p className="error">{t("Saving replaces the current targeting service and clears its key.")}</p>}
        <details open={!local}>
          <summary>{t("Model and GPU memory · {value}", { value: d.holoPrecision !== "auto" ? d.holoPrecision.toUpperCase() :
            saved.holo_precision !== "auto" ? t("Follow the launch environment") : saved.holo_nf4 ? "NF4" : "BF16" })}</summary>
          <div className="stack">
            <label className="field">
              {t("Local model folder")}
              <input spellCheck={false} value={d.holoPath} onChange={e => update({ holoPath: e.target.value })}
                placeholder={t("Folder that contains config.json")} />
            </label>
            <label className="field">
              {t("Weight precision")}
              <select value={d.holoPrecision} onChange={e => update({ holoPrecision: e.target.value as typeof d.holoPrecision })}>
                <option value="auto">{t("Follow the launch environment")}</option>
                <option value="nf4">NF4 · 4 bit</option>
                <option value="bf16">BF16 · 16 bit</option>
              </select>
              <small>{t("NF4 needs separately merged weights and bitsandbytes.")}</small>
            </label>
            <label className="field">
              {t("When to load")}
              <select value={d.holoLoad} onChange={e => update({ holoLoad: e.target.value as typeof d.holoLoad })}>
                <option value="auto">{t("Auto · NF4 at launch, BF16 on demand")}</option>
                <option value="startup">{t("Load in the background at launch")}</option>
                <option value="on_demand">{t("Load in the background when needed")}</option>
                <option value="manual">{t("Load manually only")}</option>
              </select>
            </label>
            <label className="field">
              {t("Free GPU memory after (idle minutes)")}
              <input type="number" min="0" max="1440" step="1" value={d.holoIdle}
                onChange={e => update({ holoIdle: e.target.value })} />
              <small>{t("Use 0 to keep it loaded. Unloading it yourself pauses automatic loading until the next launch.")}</small>
            </label>
            <Toggle label={t("Crop around candidate positions")} checked={d.holoZoom} change={holoZoom => update({ holoZoom })} />
          </div>
        </details>
      </>}
    </section>
  );
}
