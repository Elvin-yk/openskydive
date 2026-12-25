import {
  QWEN4_ENGINE, QWEN4_FP8_MODEL, QWEN4_LICENSE, QWEN4_MODEL, isQwen4Profile, qwen4CapabilityReport,
  qwen4ProbeIdentity,
} from "../shared/connection";
import { t } from "../shared/i18n";
import type { GatewayModelIdentity, GatewayTestResult } from "../shared/types";
import type { Editor } from "./ConnectionForm";

const readinessLabels: Record<string, string> = {
  unverified: t("Not verified"),
  ready: t("Ready"),
  unavailable: t("Unavailable"),
};

function boolLabel(value: boolean | undefined) {
  return value === true ? t("declared") : t("Not declared");
}

function architectureFacts(model?: GatewayModelIdentity) {
  const arch = model?.architecture;
  if (!arch) return "";
  const parts: string[] = [];
  if (typeof arch.layers === "number") parts.push(t("{layers} layers", { layers: arch.layers }));
  if (typeof arch.linear_attention_layers === "number" && typeof arch.full_attention_layers === "number") {
    parts.push(`${arch.linear_attention_layers} Gated DeltaNet + ${arch.full_attention_layers} Qwen Sparse Attention`);
  }
  if (typeof arch.hidden_size === "number") parts.push(`hidden ${arch.hidden_size}`);
  if (typeof arch.vision_depth === "number") parts.push(t("vision {vision_depth} layers", { vision_depth: arch.vision_depth }));
  if (typeof arch.context_length === "number") {
    parts.push(t("{context_length}M context", { context_length: Math.round(arch.context_length / 1_048_576) }));
  }
  if (typeof arch.fp8_weights_gb === "number") parts.push(t("FP8 about {fp8_weights_gb}GB", { fp8_weights_gb: arch.fp8_weights_gb }));
  if (arch.requires_trust_remote_code === true || arch.tokenizer_trust_remote_code === true) {
    parts.push(t("needs trust_remote_code"));
  }
  return parts.join(" · ");
}

export function Qwen4Panel({ draft: d, update, probe }: Editor & { probe: GatewayTestResult | null }) {
  if (!isQwen4Profile(d.profile)) return null;
  const { model, readiness } = probe
    ? qwen4ProbeIdentity(probe)
    : { model: undefined, readiness: undefined };
  const report = qwen4CapabilityReport(probe?.capabilities, {
    model, readiness, frameWidth: d.frameWidth, voice: d.voice,
  });
  const budget = report.visualBudget;
  const facts = architectureFacts(model);
  const planned = model?.planned_attachments
    ? Object.values(model.planned_attachments).filter((value): value is string => typeof value === "string")
    : [];
  return (
    <section className="qwen4-panel" aria-label={t("Qwen4-35B-A3B gateway preset")}>
      <div className="row">
        <h3>{t("Qwen4-35B-A3B gateway preset")}</h3>
        <span className="badge">{t("{QWEN4_LICENSE} · Runs on the gateway", { QWEN4_LICENSE })}</span>
      </div>
      <p>{t("{QWEN4_MODEL} / {QWEN4_FP8_MODEL} · Checked with {QWEN4_ENGINE} · Thinking off by default (enable_thinking=false, reasoning_effort=off) · compact_v2 output with optional think:/thought: lines, 1–3 actions per chunk and response confidence (one value, 0–100). The 40 canonical actions work only after the gateway negotiates them.", { QWEN4_MODEL, QWEN4_FP8_MODEL, QWEN4_ENGINE })}</p>
      <small>{t("SGLang 1.0.1 needs --trust-remote-code --reasoning-parser qwen4. Native Qwen4 doesn't work in vLLM 0.35.0.")}</small>
      <label className="field">
        {t("Qwen4 screen input")}
        <select value={d.frameWidth} onChange={e => update({ frameWidth: e.target.value })}>
          <option value="0">{t("Auto · Follow the gateway limit")}</option>
          <option value="1280">{t("720p · 1280 wide")}</option>
          <option value="1920">{t("1080p · 1920 wide")}</option>
        </select>
        <small>{t("Sets only the width this client sends. The negotiated max_frame_width still applies. For 1080p the gateway must declare at least 1920 pixels, or the test fails.")}</small>
      </label>
      {!probe ? <p>{t("The gateway hasn't been checked yet. Choose “Test Qwen4 gateway” to negotiate actions, chunk size, confidence, screen width and CrossLink native audio. Anything it does not declare stays off.")}</p> : <>
        {!probe.ok && <p className="error" role="alert">{probe.error || t("Gateway capability check failed.")}</p>}
        <dl className="qwen4-capabilities">
          <dt>{t("Model")}</dt>
          <dd>{model?.repository || model?.fp8_repository || model?.id || QWEN4_MODEL}
            {model?.base_model && <small>{t("Base {base_model}{value}", { base_model: model.base_model, value: model.license ? ` · ${model.license}` : "" })}</small>}
            {facts && <small>{facts}</small>}
          </dd>
          {(readiness || probe.ok) && <><dt>{t("Readiness")}</dt>
            <dd>{readinessLabels[String(readiness?.state || "unverified")] || String(readiness?.state || t("Not verified"))}
              {readiness?.detail && <small>{readiness.detail}</small>}
            </dd></>}
          {probe.ok && <>
            <dt>{t("Output format")}</dt>
            <dd>{report.format ? (report.format === "compact" ? "compact_v2" : report.format) : t("Not declared")}
              {report.formats.length > 0 && <small>{t("Options: {formats}", { formats: report.formats.map(item => item === "compact" ? "compact_v2" : item).join(" / ") })}</small>}
            </dd>
            <dt>{t("Actions")}</dt>
            <dd>{report.actions.length > 0 ? t("{actions} canonical actions negotiated", { actions: report.actions.length }) : t("Not declared")}
              {report.actions.length > 0 && <small>{report.actions.join(", ")}</small>}
            </dd>
            <dt>{t("Action chunk")}</dt>
            <dd>{report.maxActions !== null ? t("Up to {maxActions}", { maxActions: report.maxActions }) : t("Not declared")}</dd>
            <dt>{t("Confidence")}</dt>
            <dd>{report.confidence ? t("Metadata declared · One value, 0–100") : t("Not declared")}
              <small>{t("Calibration head: {confidenceHead}", { confidenceHead: boolLabel(report.confidenceHead) })}</small>
            </dd>
            <dt>{t("Thought line")}</dt>
            <dd>{report.thought ? t("think:/thought: optional (compact_v2)") : t("Not declared")}</dd>
            <dt>MTP</dt>
            <dd>{report.mtp ? t("Declared · {mtpLayers} layers", { mtpLayers: report.mtpLayers }) : t("Not declared")}
              <small>{t("Up to 3 actions come from protocol parsing, not MTP acceleration")}</small>
            </dd>
            <dt>{t("Screen width")}</dt>
            <dd>{report.maxFrameWidth !== null ? t("Gateway limit {maxFrameWidth}px", { maxFrameWidth: report.maxFrameWidth }) : t("Not declared by the gateway")}
              {report.requestedWidth > 0 && <small>{t("Requested {requestedWidth}px · In effect {effectiveWidth}px", { requestedWidth: report.requestedWidth, effectiveWidth: report.effectiveWidth ?? t("to be negotiated") })}</small>}
            </dd>
            {budget && (budget.name || budget.max_pixels) && <>
              <dt>{t("Vision budget")}</dt>
              <dd>{budget.name || t("Custom")}{budget.max_width ? t(" · {max_width} wide", { max_width: budget.max_width }) : ""}{budget.max_pixels ? ` · ${budget.max_pixels} px` : ""}</dd>
            </>}
            <dt>CrossLink</dt>
            <dd>{report.crosslink ? t("Native audio declared") : t("Not declared · Voice uses external STT")}
              <small>audio {boolLabel(probe.capabilities?.audio)} · incremental {boolLabel(probe.capabilities?.incremental_audio)}</small>
            </dd>
          </>}
        </dl>
        {probe.ok && <>
          {report.problems.map(problem => <p className="error" role="alert" key={problem}>{problem}</p>)}
          {report.notes.map(note => <small key={note}>{note}</small>)}
          {planned.map(note => <small key={note}>{note}</small>)}
          <p>{t("The client negotiates only actions it implements on this computer. Actions that are not negotiated never run. This check opens and closes an empty session. It sends no screenshot, task or audio.")}</p>
        </>}
      </>}
    </section>
  );
}
