import { t } from "../shared/i18n";
import { useEffect, useState } from "react";
import { daemonHeaders } from "../shared/client";

type Turn = {
  step: number; turn_ms: number; view: string; model_frame?: [number, number]; reported_model?: string;
  thinking?: "off" | "low"; requests?: number; action?: string; safety?: string; rejection?: string;
  targeting?: string; binding?: string; visible_controls?: number; hints_timeout?: boolean;
  refine_requested?: boolean; refinement?: string; holo_state?: string; effect?: string; receipt_ok?: boolean;
  input_attempted: boolean; outcome: string;
  capture_ms?: number; uia_ms?: number; encode_ms?: number; hints_ms?: number; model_ms?: number;
  first_content_ms?: number; refinement_ms?: number; safety_ms?: number; confirmation_ms?: number;
  execute_ms?: number; settle_ms?: number;
};

const views: Record<string, string> = { screen: t("Full screen"), window: t("Window"), region: t("Crop") };
const effects: Record<string, string> = {
  toggled: t("Toggle change verified"), selected: t("Selection verified"), changed: t("Screen changed"),
  unchanged: t("No screen change detected"), unknown: t("Effect not confirmed"),
  control_unchanged: t("Target control unchanged"),
};

function outcome(turn: Turn) {
  if (turn.input_attempted && !turn.receipt_ok) return t("Input result uncertain");
  if (turn.rejection) return t("Blocked · {rejection}", { rejection: turn.rejection });
  if (turn.safety === "block") return t("Blocked by the safety check");
  if (turn.effect) return effects[turn.effect];
  if (turn.input_attempted) return t("Input sent");
  return turn.outcome === "done" ? t("Turn finished") : t("No input sent");
}

function timing(turn: Turn) {
  const items: [string, number | undefined][] = [
    [t("Capture"), turn.capture_ms], [t("Controls"), turn.uia_ms], [t("Encode"), turn.encode_ms], [t("Summary"), turn.hints_ms],
    [t("Model"), turn.model_ms], [t("First text"), turn.first_content_ms], [t("Precise targeting"), turn.refinement_ms],
    [t("Safety check"), turn.safety_ms], [t("Confirmation"), turn.confirmation_ms], [t("Execute"), turn.execute_ms], [t("Observe"), turn.settle_ms],
  ];
  return items.flatMap(([name, ms]) => ms == null ? [] : [name + " " + Math.round(ms)]).join(" · ");
}

/** Read only when opened. The daemon retains the last eight summaries for this task. */
export function FlashDiagnostics({ http, token = "", revision }: { http: string; token?: string; revision?: number }) {
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    const reload = () => setRefresh(n => n + 1);
    window.addEventListener("focus", reload);
    async function load() {
      try {
        const res = await fetch(http + "/api/status", {
          signal: controller.signal,
          cache: "no-store",
          headers: daemonHeaders(token),
        });
        if (!res.ok) throw new Error();
        const data = await res.json();
        if (controller.signal.aborted) return;
        setError(data.settings.connection_revision === revision ? "" : t("The connection changed. Open Settings again."));
        setTurns(data.status.flash_turns || []);
      } catch {
        if (!controller.signal.aborted) setError(t("Couldn't read diagnostics on this computer."));
      }
    }
    void load();
    return () => { controller.abort(); window.removeEventListener("focus", reload); };
  }, [http, token, revision, open, refresh]);

  return (
    <details onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>{t("Recent Flash requests · Local diagnostics")}</summary>
      <div className="stack flash-log">
        <div className="row">
          <small>{t("The latest task, up to 8 turns. Times are in ms, and some steps overlap.")}</small>
          <button type="button" className="btn subtle" onClick={() => setRefresh(n => n + 1)}>{t("Refresh")}</button>
        </div>
        {error ? <p className="error">{error}</p> : !turns.length ? <p>{t("No Flash requests yet. Local shortcuts don't need the model.")}</p> :
          turns.slice().reverse().map((turn, i) => (
            <div className="flash-step" key={i}>
              <div className="row">
                <strong>{t("Step {step} · {action}", { step: turn.step, action: turn.action || t("no action") })}</strong>
                <span>{Math.round(turn.turn_ms)} ms</span>
              </div>
              <p>{outcome(turn)}</p>
              <small>{[views[turn.view], turn.model_frame?.join(" × "), turn.thinking === "low" ? t("Light thinking") : t("Thinking off"),
                turn.hints_timeout ? t("Summary timed out") : turn.visible_controls ? t("{visible_controls} controls", { visible_controls: turn.visible_controls }) : "",
                turn.binding === "number" ? t("Targeted by number") : turn.binding === "control" ? t("Matched a local control") : turn.targeting === "point" ? t("Visual coordinates") : "",
                turn.refine_requested && (turn.binding ? t("Precise targeting skipped") : turn.refinement === "unchanged" ? t("Kept original coordinates") : turn.refinement && t("Precisely targeted")),
                turn.holo_state && "Holo " + turn.holo_state].filter(Boolean).join(" · ")}</small>
              <small>{timing(turn)}</small>
              {turn.reported_model && <small>{t("Service returned {reported_model} · {requests} requests", { reported_model: turn.reported_model, requests: turn.requests })}</small>}
            </div>
          ))}
      </div>
    </details>
  );
}
