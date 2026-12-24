import {
  QWEN4_ENGINE, QWEN4_FP8_MODEL, QWEN4_LICENSE, QWEN4_MODEL, isQwen4Profile, qwen4CapabilityReport,
  qwen4ProbeIdentity,
} from "../shared/connection";
import type { GatewayModelIdentity, GatewayTestResult } from "../shared/types";
import type { Editor } from "./ConnectionForm";

const readinessLabels: Record<string, string> = {
  unverified: "未验证",
  ready: "就绪",
  unavailable: "不可用",
};

function boolLabel(value: boolean | undefined) {
  return value === true ? "已声明" : "未声明";
}

function architectureFacts(model?: GatewayModelIdentity) {
  const arch = model?.architecture;
  if (!arch) return "";
  const parts: string[] = [];
  if (typeof arch.layers === "number") parts.push(`${arch.layers} 层`);
  if (typeof arch.linear_attention_layers === "number" && typeof arch.full_attention_layers === "number") {
    parts.push(`${arch.linear_attention_layers} Gated DeltaNet + ${arch.full_attention_layers} Qwen Sparse Attention`);
  }
  if (typeof arch.hidden_size === "number") parts.push(`hidden ${arch.hidden_size}`);
  if (typeof arch.vision_depth === "number") parts.push(`vision ${arch.vision_depth} 层`);
  if (typeof arch.context_length === "number") {
    parts.push(`${Math.round(arch.context_length / 1_048_576)}M 上下文`);
  }
  if (typeof arch.fp8_weights_gb === "number") parts.push(`FP8 约 ${arch.fp8_weights_gb}GB`);
  if (arch.requires_trust_remote_code === true || arch.tokenizer_trust_remote_code === true) {
    parts.push("需 trust_remote_code");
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
    <section className="qwen4-panel" aria-label="Qwen4-35B-A3B 网关预设">
      <div className="row">
        <h3>Qwen4-35B-A3B 网关预设</h3>
        <span className="badge">{QWEN4_LICENSE} · 网关端推理</span>
      </div>
      <p>{QWEN4_MODEL} / {QWEN4_FP8_MODEL} · {QWEN4_ENGINE} 验证 · 默认关闭 thinking（<code>enable_thinking=false</code>，<code>reasoning_effort=off</code>）· 输出 compact_v2，支持可选 <code>think:</code>/<code>thought:</code> 行、1–3 动作块与响应级 confidence（0–100 单一标量）。40 个规范动作只有在网关协商后才可用。</p>
      <small>SGLang 1.0.1 需 <code>--trust-remote-code --reasoning-parser qwen4</code>；vLLM 0.35.0 原生 Qwen4 不可用。</small>
      <label className="field">
        Qwen4 画面输入
        <select value={d.frameWidth} onChange={e => update({ frameWidth: e.target.value })}>
          <option value="0">自动 · 跟随网关上限</option>
          <option value="1280">720p · 宽 1280</option>
          <option value="1920">1080p · 宽 1920</option>
        </select>
        <small>仅设置客户端发送宽度；网关协商的 max_frame_width 仍会封顶。选择 1080p 时网关必须声明 ≥1920 像素，否则测试失败关闭。</small>
      </label>
      {!probe ? <p>尚未检测网关。点击「测试 Qwen4 网关能力」协商动作集合、动作块上限、置信度、画面宽度与 CrossLink 原生音频；未声明的能力按失败关闭处理。</p> : <>
        {!probe.ok && <p className="error" role="alert">{probe.error || "网关能力检测失败。"}</p>}
        <dl className="qwen4-capabilities">
          <dt>模型</dt>
          <dd>{model?.repository || model?.fp8_repository || model?.id || QWEN4_MODEL}
            {model?.base_model && <small>基座 {model.base_model}{model.license ? ` · ${model.license}` : ""}</small>}
            {facts && <small>{facts}</small>}
          </dd>
          {(readiness || probe.ok) && <><dt>就绪状态</dt>
            <dd>{readinessLabels[String(readiness?.state || "unverified")] || String(readiness?.state || "未验证")}
              {readiness?.detail && <small>{readiness.detail}</small>}
            </dd></>}
          {probe.ok && <>
            <dt>输出格式</dt>
            <dd>{report.format ? (report.format === "compact" ? "compact_v2" : report.format) : "未声明"}
              {report.formats.length > 0 && <small>可选 {report.formats.map(item => item === "compact" ? "compact_v2" : item).join(" / ")}</small>}
            </dd>
            <dt>动作集合</dt>
            <dd>{report.actions.length > 0 ? `${report.actions.length} 个已协商规范动作` : "未声明"}
              {report.actions.length > 0 && <small>{report.actions.join(", ")}</small>}
            </dd>
            <dt>动作块</dt>
            <dd>{report.maxActions !== null ? `最多 ${report.maxActions} 个` : "未声明"}</dd>
            <dt>置信度</dt>
            <dd>{report.confidence ? "元数据已声明 · 0–100 单一标量" : "未声明"}
              <small>校准头{boolLabel(report.confidenceHead)}</small>
            </dd>
            <dt>思考行</dt>
            <dd>{report.thought ? "think:/thought: 可选（compact_v2）" : "未声明"}</dd>
            <dt>MTP</dt>
            <dd>{report.mtp ? `已声明 · ${report.mtpLayers} 层` : "未声明"}
              <small>最多 3 个动作来自协议解析，不宣称 MTP 加速</small>
            </dd>
            <dt>画面宽度</dt>
            <dd>{report.maxFrameWidth !== null ? `网关上限 ${report.maxFrameWidth}px` : "网关未声明"}
              {report.requestedWidth > 0 && <small>请求 {report.requestedWidth}px · 生效 {report.effectiveWidth ?? "待协商"}px</small>}
            </dd>
            {budget && (budget.name || budget.max_pixels) && <>
              <dt>视觉预算</dt>
              <dd>{budget.name || "自定义"}{budget.max_width ? ` · 宽 ${budget.max_width}` : ""}{budget.max_pixels ? ` · ${budget.max_pixels} px` : ""}</dd>
            </>}
            <dt>CrossLink</dt>
            <dd>{report.crosslink ? "原生音频已声明" : "未声明 · 语音使用外部 STT"}
              <small>audio {boolLabel(probe.capabilities?.audio)} · incremental {boolLabel(probe.capabilities?.incremental_audio)}</small>
            </dd>
          </>}
        </dl>
        {probe.ok && <>
          {report.problems.map(problem => <p className="error" role="alert" key={problem}>{problem}</p>)}
          {report.notes.map(note => <small key={note}>{note}</small>)}
          {planned.map(note => <small key={note}>{note}</small>)}
          <p>客户端只协商并广告本机实际实现的动作子集；未协商的动作不会执行。本检测打开并关闭空会话，不发送截图、任务或音频。</p>
        </>}
      </>}
    </section>
  );
}
