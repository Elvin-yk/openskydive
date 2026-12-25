import React, { useRef, useState } from "react";
import { daemonHeaders } from "../shared/client";
import type { ClientSettings } from "../shared/types";
import { voiceLabels } from "./ConnectionForm";

type Destination = NonNullable<ClientSettings["connection"]> & {
  url: string; model: string; service: string; controls_shared: boolean; has_key: boolean;
};
type Preview = {
  token: string; before: Destination; after: Destination; cleared: string[]; backup: string;
};

const credential: Record<string, string> = {
  api_key: "视觉 API 密钥", api_key_env: "密钥变量绑定", stt_api_key: "转写密钥", gateway_token: "网关令牌",
};

function address(value: unknown) {
  if (typeof value !== "string" || /[@?#\\\s\u0000-\u001f]/u.test(value)) {
    throw new Error("请检查服务地址，移除内嵌凭据、空白、查询参数和片段。");
  }
  return value;
}

async function readRoute(file: File) {
  if (file.size > 1024 * 1024) throw new Error("请选择不超过 1 MB 的 config.json。");
  let config;
  try {
    config = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()));
  } catch {
    throw new Error("文件无法读取，请选择 UTF-8 编码的 JSON 配置。");
  }
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new Error("未找到连接配置。");
  // Only primitives from the active route can leave this renderer. Never send the file itself.
  if ("gateway_url" in config && address(config.gateway_url)) {
    const { gateway_url, gateway_profile = "auto", realtime = false } = config;
    if (gateway_profile === "native-realtime") throw new Error("此配置需要开启语音，请在持续会话中手动设置。");
    if (typeof gateway_profile !== "string" || typeof realtime !== "boolean") throw new Error("网关配置格式不正确。");
    return { gateway_url, gateway_profile, realtime };
  }
  const { provider, model = "", base_url } = config;
  if (typeof provider !== "string" || !provider || typeof model !== "string" || typeof base_url !== "string") {
    throw new Error("缺少直连服务或 API 地址，请手动配置。");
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
    <div>{route.architecture} · {route.transport === "gateway" ? "网关" : "直连"} · {route.service}</div>
    {route.url && <div>{route.url}</div>}
    {codex && <div>Codex CLI → OpenAI</div>}
    {route.model && <div>{route.model}</div>}
    {tier && <p>{saved.tier_mode === "L1" ? "截图只发至" : "截图也可能发至"} {tier}</p>}
    {monitor && <p>文字复核 · {monitor}</p>}
    {!codex && saved.grounder_base_url && saved.grounder_model &&
      <p>定位截图 · {saved.grounder_base_url === "local://holo" ? "本机 Holo" : saved.grounder_base_url}</p>}
    <p>{voiceLabels[route.voice]}</p>
    <p>{route.controls_shared ? "共享控件提示" : "不共享控件提示"} · {route.has_key ? "已绑定密钥" : "未绑定密钥"}</p>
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
      if (response.status === 409) throw new Error("请停止任务和语音，重新打开设置并再次预览。");
      if (!response.ok) throw new Error(response.status === 400
        ? "没有可导入的变更，请检查连接是否已相同或不受支持。" : "导入失败，请检查本机配置目录能否写入。");
      const result = await response.json();
      if (selected) setPreview(result);
      else {
        dialog.current?.close();
        onApplied(result);
      }
    } catch (err) {
      setPreview(null);
      setError(err instanceof Error ? err.message : "无法处理此配置。");
    } finally {
      setBusy(false);
    }
  }

  return <>
    <button type="button" className="link" disabled={dirty} title={dirty ? "请先保存或撤销修改" : ""}
      onClick={() => dialog.current?.showModal()}>导入旧连接</button>
    <dialog ref={dialog} className="import" aria-labelledby="import-title"
      onCancel={event => { if (busy) event.preventDefault(); }}
      onClose={() => { setPreview(null); setError(""); }}>
      <h2 id="import-title">导入旧连接</h2>
      <p>选择旧的 config.json。仅提取当前服务的地址、协议和模型。密钥、权限、录制和语音设置均不导入。</p>
      <input ref={file} type="file" hidden accept=".json,application/json" aria-label="选择旧配置"
        onChange={event => {
          const selected = event.target.files?.[0];
          event.target.value = "";
          if (selected) void request(selected);
        }} />
      {preview && <>
        <div className="fields">
          <DestinationCard title="当前连接" route={preview.before} saved={saved} />
          <DestinationCard title="导入后" route={preview.after} saved={saved} />
        </div>
        {preview.cleared.length > 0 &&
          <p className="error">将清除{preview.cleared.map(key => credential[key]).join("、")}，需要时请重新填写。</p>}
        <p>请核对画面接收地址。导入后只用键盘，语音需重新选择。</p>
        <p>确认会覆盖同目录的 {preview.backup}，其中可能包含原密钥，请勿分享。恢复时先关闭客户端服务，再用该文件替换 config.json。</p>
      </>}
      {error && <p className="error" role="alert">{error}</p>}
      <div className="row">
        <button type="button" className="btn" disabled={busy} onClick={() => dialog.current?.close()}>取消</button>
        {preview
          ? <button type="button" className="btn primary" disabled={busy} onClick={() => void request()}>备份并导入</button>
          : <button type="button" className="btn primary" disabled={busy} onClick={() => file.current?.click()}>选择文件并预览</button>}
      </div>
    </dialog>
  </>;
}
