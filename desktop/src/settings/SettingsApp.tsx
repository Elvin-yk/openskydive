import React, { useEffect, useState } from "react";
import type { ClientSettings, GatewayTestResult, ProviderTestResult } from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:9998";

const LLM_PRESETS = [
  { label: "OpenAI", base_url: "https://api.openai.com/v1", model: "gpt-4.1" },
  { label: "OpenRouter", base_url: "https://openrouter.ai/api/v1", model: "openai/gpt-4.1" },
  { label: "阿里云百炼 (Qwen-VL)", base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-vl-max" },
  { label: "Gemini (OpenAI兼容)", base_url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
  { label: "Ollama 本地", base_url: "http://127.0.0.1:11434/v1", model: "qwen2.5vl:7b" },
];

const STT_MODEL_PRESETS = [
  { label: "OpenAI Whisper", model: "whisper-1" },
  { label: "GPT-4o Mini Transcribe", model: "gpt-4o-mini-transcribe" },
  { label: "Groq Whisper Turbo", model: "whisper-large-v3-turbo" },
  { label: "SenseVoiceSmall", model: "FunAudioLLM/SenseVoiceSmall" },
];

type Protocols = Record<string, { label: string; base_url: string; model: string }>;
type TabKey = "llm" | "voice" | "safety";

export function SettingsApp() {
  const [daemonHttp, setDaemonHttp] = useState(DEFAULT_HTTP);
  const [tab, setTab] = useState<TabKey>("llm");
  const [loading, setLoading] = useState(true);
  const [settings, setSettings] = useState<ClientSettings | null>(null);

  // A gateway never supplies its private model or credentials to a client.
  const [protocols, setProtocols] = useState<Protocols>({});
  const [provider, setProvider] = useState("openai");
  const [codexFast, setCodexFast] = useState(false);
  const [baseUrl, setBaseUrl] = useState("https://api.openai.com/v1");
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState("gpt-4.1");
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [testing, setTesting] = useState(false);
  const [testMsg, setTestMsg] = useState("");
  const [testOk, setTestOk] = useState<boolean | null>(null);

  // Voice fields
  const [sttBaseUrl, setSttBaseUrl] = useState("");
  const [sttApiKey, setSttApiKey] = useState("");
  const [sttModel, setSttModel] = useState("whisper-1");
  const [voiceLang, setVoiceLang] = useState("");
  const [voiceAutoSend, setVoiceAutoSend] = useState(true);
  const [voiceTts, setVoiceTts] = useState(false);

  // Safety & Advanced fields
  const [policy, setPolicy] = useState<ClientSettings["policy"]>("balanced");
  const [takeoverGuard, setTakeoverGuard] = useState(true);
  const [focusGuard, setFocusGuard] = useState(true);
  const [focusGuardWindows, setFocusGuardWindows] = useState("");
  const [autoOverlay, setAutoOverlay] = useState(true);
  const [recordTrajectory, setRecordTrajectory] = useState(false);
  const [visionOnly, setVisionOnly] = useState(false);
  const [localFastCommands, setLocalFastCommands] = useState(true);
  const [useGateway, setUseGateway] = useState(false);
  const [gatewayUrl, setGatewayUrl] = useState("");
  const [gatewayToken, setGatewayToken] = useState("");
  const [gatewayProfile, setGatewayProfile] = useState("auto");
  const [gwTesting, setGwTesting] = useState(false);
  const [gwTestMsg, setGwTestMsg] = useState("");
  const [gwTestOk, setGwTestOk] = useState<boolean | null>(null);

  const [saving, setSaving] = useState(false);
  const [saveMsg, setSaveMsg] = useState("");
  const [saveErr, setSaveErr] = useState(false);

  const useCodex = !useGateway && provider === "codex";
  const sameApi = provider === settings?.provider && baseUrl.trim().replace(/\/+$/, "") === settings.effective_base_url;
  const savedApiKey = sameApi && settings?.has_api_key;
  const savedToken = settings?.gateway_url === gatewayUrl.trim() && settings?.has_gateway_token;
  const savedSttKey = settings?.stt_base_url === sttBaseUrl.trim() && settings?.has_stt_api_key;
  const resetTest = () => {
    setAvailableModels([]);
    setApiKey("");
    setTestMsg("");
    setTestOk(null);
  };
  const chooseProvider = (id: string, preset?: { base_url: string; model: string }) => {
    const prior = id === settings?.provider ? settings : undefined;
    const spec = preset || protocols[id];
    setProvider(id);
    setCodexFast(id === "codex" && prior?.codex_fast === true);
    setBaseUrl((!preset && prior?.effective_base_url) || spec?.base_url || "");
    setModel(id === "codex" ? prior?.model || "" : (!preset && prior?.effective_model) || spec?.model || "");
    resetTest();
    if (!sttBaseUrl.trim()) setSttApiKey("");
  };
  const changeGateway = (url: string) => {
    setGatewayUrl(url);
    setGatewayToken("");
    setGwTestMsg("");
    setGwTestOk(null);
  };

  const hydrate = (s: ClientSettings) => {
    setSettings(s);
    setProvider(s.gateway_url ? "" : s.provider);
    setCodexFast(s.provider === "codex" && s.codex_fast === true);
    setBaseUrl(s.base_url || s.effective_base_url || "");
    // Keep the blank model override distinct from the default supplied by Fast.
    setModel(s.provider === "codex" ? s.model || "" : s.model || s.effective_model || "");
    setSttBaseUrl(s.stt_base_url || "");
    setSttModel(s.stt_model || s.effective_stt_model || "whisper-1");
    setVoiceLang(s.voice_lang || "");
    setVoiceAutoSend(s.voice_auto_send !== false);
    setVoiceTts(Boolean(s.voice_tts));
    setPolicy(s.policy || "balanced");
    setTakeoverGuard(s.takeover_guard !== false);
    setFocusGuard(s.focus_guard !== false);
    setFocusGuardWindows(s.focus_guard_windows || "");
    setAutoOverlay(s.auto_overlay !== false);
    setRecordTrajectory(Boolean(s.record_trajectory));
    setVisionOnly(s.vision_only === true);
    setLocalFastCommands(s.local_fast_commands !== false);
    setUseGateway(Boolean(s.gateway_url));
    setGatewayUrl(s.gateway_url || "");
    setGatewayProfile(s.realtime && s.gateway_profile === "auto" ? "realtime" : s.gateway_profile || "auto");
  };

  useEffect(() => {
    let alive = true;
    async function load() {
      try {
        const cfg = window.skydiveShell
          ? await window.skydiveShell.getConfig()
          : { daemonHttp: DEFAULT_HTTP };
        const httpBase = (cfg.daemonHttp || DEFAULT_HTTP).replace(/\/$/, "");
        if (!alive) return;
        setDaemonHttp(httpBase);
        const res = await fetch(`${httpBase}/api/settings`);
        if (res.ok) {
          const data = (await res.json()) as ClientSettings;
          if (alive) hydrate(data);
          const list = await fetch(`${httpBase}/api/providers`);
          if (alive && list.ok) setProtocols(await list.json());
        }
      } catch {
        // ignore
      } finally {
        if (alive) setLoading(false);
      }
    }
    load();
    return () => {
      alive = false;
    };
  }, []);

  const handleTest = async () => {
    if (testing) return;
    setTesting(true);
    setTestOk(null);
    setTestMsg("正在测试连接并拉取模型列表...");
    try {
      const res = await fetch(`${daemonHttp}/api/provider/test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider,
          base_url: baseUrl.trim(),
          api_key: apiKey.trim() || undefined,
        }),
      });
      const data = (await res.json()) as ProviderTestResult;
      setTestOk(Boolean(data.ok));
      if (data.ok) {
        setAvailableModels(data.models || []);
        setTestMsg(`连接成功 · ${data.latency_ms} ms · ${data.models.length} 个模型可用`);
        if (!model.trim() && data.models.length > 0) {
          setModel(data.models[0]);
        }
      } else {
        setTestMsg(data.error || `连接失败 (HTTP ${data.status})`);
      }
    } catch (err) {
      setTestOk(false);
      setTestMsg(err instanceof Error ? err.message : "无法连接到本地服务");
    } finally {
      setTesting(false);
    }
  };

  const handleTestGateway = async () => {
    if (gwTesting) return;
    const raw = gatewayUrl.trim();
    if (!raw) {
      setGwTestOk(false);
      setGwTestMsg("请先输入网关地址（如 127.0.0.1:8780）");
      return;
    }
    setGwTesting(true);
    setGwTestOk(null);
    setGwTestMsg("正在检测网关连通性与握手...");
    try {
      const res = await fetch(`${daemonHttp}/api/gateway/test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gateway_url: raw,
          gateway_token: gatewayToken.trim() || undefined,
        }),
      });
      const data = (await res.json()) as GatewayTestResult;
      setGwTestOk(Boolean(data.ok));
      if (data.gateway_url) {
        setGatewayUrl(data.gateway_url);
      }
      if (data.ok) {
        const modes = (data.modes || []).join(" / ") || "step";
        setGwTestMsg(`网关连接成功 · ${data.latency_ms} ms · 模式: ${modes}`);
      } else {
        setGwTestMsg(data.error || "网关连接失败，请确认网关已启动");
      }
    } catch (err) {
      setGwTestOk(false);
      setGwTestMsg(err instanceof Error ? err.message : "无法连接到本地客户端服务");
    } finally {
      setGwTesting(false);
    }
  };

  const handleSave = async () => {
    if (saving) return;
    if (useGateway && !gatewayUrl.trim()) {
      setSaveErr(true);
      setSaveMsg("请填写网关地址（例如 127.0.0.1:8780）");
      return;
    }
    setSaving(true);
    setSaveErr(false);
    setSaveMsg("保存中...");
    try {
      const patch: Record<string, unknown> = {
        stt_base_url: sttBaseUrl.trim(),
        stt_model: sttModel.trim() || "whisper-1",
        voice_lang: voiceLang.trim(),
        voice_auto_send: voiceAutoSend,
        voice_tts: voiceTts,
        policy,
        takeover_guard: takeoverGuard,
        focus_guard: focusGuard,
        focus_guard_windows: focusGuardWindows.trim(),
        auto_overlay: autoOverlay,
        record_trajectory: recordTrajectory,
        vision_only: visionOnly,
        local_fast_commands: localFastCommands,
        gateway_url: useGateway ? gatewayUrl.trim() : "",
        gateway_profile: gatewayProfile || "auto",
      };
      const realtime = useGateway && ["realtime", "local-realtime"].includes(gatewayProfile);
      patch.realtime = realtime;
      if (realtime || (useGateway && gatewayProfile === "step")) patch.temporal_context = realtime;
      if (!useGateway && provider) {
        patch.provider = provider;
        patch.model = model.trim();
        if (useCodex) {
          patch.codex_fast = codexFast;
        } else {
          patch.base_url = baseUrl.trim();
          if (apiKey.trim()) patch.api_key = apiKey.trim();
        }
      } else if (useGateway && gatewayToken.trim()) {
        patch.gateway_token = gatewayToken.trim();
      }
      if (!useCodex && sttApiKey.trim()) patch.stt_api_key = sttApiKey.trim();

      const res = await fetch(`${daemonHttp}/api/settings`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || "保存失败");
      }
      const next = (await res.json()) as ClientSettings;
      hydrate(next);
      setApiKey("");
      setSttApiKey("");
      setGatewayToken("");
      setSaveMsg(useGateway ? "网关配置已保存并立即生效" : "设置已保存并立即生效");
      window.setTimeout(() => setSaveMsg(""), 2600);
    } catch (err) {
      setSaveErr(true);
      setSaveMsg(err instanceof Error ? err.message : "保存失败");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="settings-shell">
      {/* Custom draggable titlebar */}
      <header className="st-titlebar">
        <div className="st-brand">
          <span className="st-orb-dot" />
          <span>OpenSkydive 设置</span>
        </div>
        <div className="st-win-actions">
          <button
            type="button"
            className="st-win-btn"
            onClick={() => window.skydiveShell?.minimizeSettings()}
            title="最小化"
          >
            —
          </button>
          <button
            type="button"
            className="st-win-btn close"
            onClick={() => window.skydiveShell?.closeSettings()}
            title="关闭设置窗口"
          >
            ✕
          </button>
        </div>
      </header>

      <div className="st-layout">
        <nav className="st-nav">
          <button
            type="button"
            className={`st-nav-item ${tab === "llm" ? "active" : ""}`}
            onClick={() => setTab("llm")}
          >
            网关与模型
          </button>
          <button
            type="button"
            className={`st-nav-item ${tab === "voice" ? "active" : ""}`}
            onClick={() => setTab("voice")}
          >
            语音输入与播报
          </button>
          <button
            type="button"
            className={`st-nav-item ${tab === "safety" ? "active" : ""}`}
            onClick={() => setTab("safety")}
          >
            安全与高级
          </button>
          <div className="st-nav-spacer" />
          <button
            type="button"
            className="st-nav-link"
            onClick={() => window.skydiveShell?.openInspector()}
          >
            Web 调试台 ↗
          </button>
        </nav>

        <main className="st-content">
          {loading ? (
            <div className="st-loading">正在加载配置...</div>
          ) : (
            <>
              {tab === "llm" && (
                <section className="st-section">
                  <h2>连接方式</h2>
                  <div className="st-presets" style={{ marginBottom: 14 }}>
                    <button
                      type="button"
                      className={`st-btn ${useGateway ? "primary" : "secondary"}`}
                      onClick={() => {
                        setUseGateway(true);
                        if (!gatewayUrl.trim()) changeGateway("ws://127.0.0.1:8780/gateway/v1/ws");
                      }}
                    >
                      推理网关（只需填地址）
                    </button>
                    <button
                      type="button"
                      className={`st-btn ${!useGateway ? "primary" : "secondary"}`}
                      onClick={() => setUseGateway(false)}
                    >
                      直连模型
                    </button>
                  </div>

                  {useGateway ? (
                    <>
                      <p className="st-desc">
                        启动好推理网关（如 SGLang / vLLM / 云端路由网关）后，<strong>只需填写网关地址并保存</strong>即可，客户端无需配置任何模型 API Key。支持简写如 <code>127.0.0.1:8780</code> 或 <code>http://127.0.0.1:8780</code>，会自动补全为 <code>/gateway/v1/ws</code>。
                      </p>

                      <div className="st-presets">
                        <button
                          type="button"
                          className="st-chip"
                          onClick={() => changeGateway("ws://127.0.0.1:8780/gateway/v1/ws")}
                        >
                          本机默认 (127.0.0.1:8780)
                        </button>
                      </div>

                      <div className="st-field">
                        <label>网关地址 (Gateway URL)</label>
                        <input
                          value={gatewayUrl}
                          disabled={gwTesting}
                          onChange={(e) => changeGateway(e.target.value)}
                          placeholder="127.0.0.1:8780 或 ws://127.0.0.1:8780/gateway/v1/ws"
                        />
                      </div>

                      <div className="st-grid-2">
                        <div className="st-field">
                          <label>
                            Gateway Token（可选）{" "}
                            {savedToken && <span className="st-badge">已保存</span>}
                          </label>
                          <input
                            type="password"
                            value={gatewayToken}
                            onChange={(e) => setGatewayToken(e.target.value)}
                            disabled={gwTesting}
                            placeholder={savedToken ? "••••••••（留空保持不变）" : "网关未设鉴权可留空"}
                          />
                        </div>
                        <div className="st-field">
                          <label>路由模式 (Profile)</label>
                          <select value={gatewayProfile} onChange={(e) => setGatewayProfile(e.target.value)}>
                            <option value="auto">auto — 自动选择最优路由</option>
                            <option value="realtime">realtime — 全双工实时优先</option>
                            <option value="local-realtime">local-realtime — 本地低延迟优先</option>
                            <option value="low-latency">low-latency — 极速优先</option>
                            <option value="step">step — 常规分步模式</option>
                          </select>
                        </div>
                      </div>

                      <div className="st-test-row">
                        <button
                          type="button"
                          className="st-btn secondary"
                          onClick={handleTestGateway}
                          disabled={gwTesting}
                        >
                          {gwTesting ? "检测中..." : "测试网关连接"}
                        </button>
                        {gwTestMsg && (
                          <span className={`st-hint ${gwTestOk === true ? "ok" : gwTestOk === false ? "err" : ""}`}>
                            {gwTestMsg}
                          </span>
                        )}
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="st-field">
                        <label>模型后端</label>
                        <select value={provider} disabled={testing} onChange={(e) => chooseProvider(e.target.value)}>
                          {settings?.gateway_url && <option value="">恢复上次直连配置</option>}
                          {Object.entries(protocols).map(([key, p]) => (
                            <option key={key} value={key}>{p.label}</option>
                          ))}
                        </select>
                      </div>
                      {provider === "" ? (
                        <p className="st-desc">保存后恢复本机的直连配置，或选择接口协议重新配置。</p>
                      ) : provider === "mock" ? (
                        <p className="st-desc">仅供虚拟桌面演示，无需 API Key。</p>
                      ) : useCodex ? (
                        <>
                          <p className="st-desc">
                            请先在本机运行 <code>codex login</code> 登录 ChatGPT。任务和截图会发送到云端。
                            Codex 只返回动作建议，OpenSkydive 按当前安全策略执行。切换后会清除之前的直连密钥。
                          </p>
                          <div className="st-field">
                            <label>模型 ID（可选）</label>
                            <input
                              value={model}
                              onChange={(e) => setModel(e.target.value)}
                              placeholder={codexFast ? "gpt-6.3-astra" : "使用 Codex 默认模型"}
                            />
                          </div>
                          <label className="st-toggle">
                            <input type="checkbox" checked={codexFast} onChange={(e) => setCodexFast(e.target.checked)} />
                            <span>请求 Fast 加速（可选）</span>
                          </label>
                          <p className="st-desc">
                            开启后，模型 ID 留空时使用 <code>gpt-6.3-astra</code>。该模型的 Fast 档通常消耗标准档的 2 倍额度，以你的 ChatGPT 套餐为准。
                          </p>
                        </>
                      ) : (<>
                      <p className="st-desc">
                        请选支持截图输入的视觉模型。更换协议或接口地址会清除原密钥。下方预设均使用 OpenAI 兼容接口。
                      </p>

                      <div className="st-presets">
                        {LLM_PRESETS.map((p) => (
                          <button
                            key={p.label}
                            type="button"
                            className="st-chip"
                            disabled={testing}
                            onClick={() => chooseProvider("openai", p)}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>

                      <div className="st-field">
                        <label>API Base URL</label>
                        <input
                          value={baseUrl}
                          disabled={testing}
                          onChange={(e) => {
                            setBaseUrl(e.target.value);
                            resetTest();
                            if (!sttBaseUrl.trim()) setSttApiKey("");
                          }}
                          placeholder={protocols[provider]?.base_url}
                        />
                      </div>

                      <div className="st-field">
                        <label>
                          API Key{" "}
                          <span className="st-badge">
                            {savedApiKey ? "已保存" : "未设置（本地模型可留空）"}
                          </span>
                        </label>
                        <input
                          type="password"
                          value={apiKey}
                          disabled={testing}
                          onChange={(e) => { setApiKey(e.target.value); setTestMsg(""); }}
                          placeholder={savedApiKey ? "••••••••（留空保持不变）" : "sk-..."}
                        />
                      </div>

                      <div className="st-field">
                        <label>视觉模型 Model ID</label>
                        <input
                          list="st-model-list"
                          value={model}
                          onChange={(e) => setModel(e.target.value)}
                          placeholder={protocols[provider]?.model || "视觉模型 ID"}
                        />
                        <datalist id="st-model-list">
                          {availableModels.map((m) => (
                            <option key={m} value={m} />
                          ))}
                        </datalist>
                      </div>

                      <div className="st-test-row">
                        <button
                          type="button"
                          className="st-btn secondary"
                          onClick={handleTest}
                          disabled={testing}
                        >
                          {testing ? "测试中..." : "测试连接并拉取模型"}
                        </button>
                        {testMsg && (
                          <span className={`st-hint ${testOk === true ? "ok" : testOk === false ? "err" : ""}`}>
                            {testMsg}
                          </span>
                        )}
                      </div>
                      </>)}
                    </>
                  )}
                </section>
              )}

              {tab === "voice" && useCodex && (
                <section className="st-section">
                  <h2>语音输入</h2>
                  <p className="st-desc">Codex CLI 暂只支持文字指令，请在悬浮球中输入任务。</p>
                </section>
              )}
              {tab === "voice" && !useCodex && (
                <section className="st-section">
                  <h2>语音输入（OpenAI Whisper 兼容）</h2>
                  <p className="st-desc">
                    默认使用推理网关或同一 OpenAI 兼容接口调用 <code>/audio/transcriptions</code>。
                    如果主模型不支持转写，请单独配置语音接口和密钥。
                  </p>

                  <div className="st-presets">
                    {STT_MODEL_PRESETS.map((p) => (
                      <button
                        key={p.model}
                        type="button"
                        className="st-chip"
                        onClick={() => setSttModel(p.model)}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>

                  <div className="st-grid-2">
                    <div className="st-field">
                      <label>语音识别模型 (STT Model)</label>
                      <input
                        value={sttModel}
                        onChange={(e) => setSttModel(e.target.value)}
                        placeholder="whisper-1"
                      />
                    </div>
                    <div className="st-field">
                      <label>识别语言</label>
                      <select value={voiceLang} onChange={(e) => setVoiceLang(e.target.value)}>
                        <option value="">自动检测</option>
                        <option value="zh">中文 (zh)</option>
                        <option value="en">English (en)</option>
                        <option value="ja">日本語 (ja)</option>
                      </select>
                    </div>
                  </div>

                  <div className="st-field">
                    <label>独立 STT Base URL（可选，留空则复用大模型 API 地址）</label>
                    <input
                      value={sttBaseUrl}
                      onChange={(e) => { setSttBaseUrl(e.target.value); setSttApiKey(""); }}
                      placeholder={settings?.effective_base_url || "https://api.openai.com/v1"}
                    />
                  </div>

                  <div className="st-field">
                    <label>
                      独立 STT API Key（可选）{" "}
                      {savedSttKey && <span className="st-badge">已单独保存</span>}
                    </label>
                    <input
                      type="password"
                      value={sttApiKey}
                      onChange={(e) => setSttApiKey(e.target.value)}
                      placeholder={
                        savedSttKey
                          ? "••••••••（留空保持不变）"
                          : "使用独立地址时，请单独配置密钥"
                      }
                    />
                  </div>

                  <div className="st-toggles">
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={voiceAutoSend}
                        onChange={(e) => setVoiceAutoSend(e.target.checked)}
                      />
                      <span>语音识别完成后自动发送执行（取消勾选则仅填入输入框）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={voiceTts}
                        onChange={(e) => setVoiceTts(e.target.checked)}
                      />
                      <span>任务完成或提问时朗读回复（TTS）</span>
                    </label>
                  </div>

                  <div className="st-shortcut-card">
                    <div>
                      <kbd>Ctrl+Shift+V</kbd> 开始 / 停止语音输入（说完停顿 1.5 秒自动转写）
                    </div>
                    <div>
                      <kbd>Ctrl+Shift+Space</kbd> 展开 / 收起悬浮球文字输入框
                    </div>
                    <div>
                      <kbd>Ctrl+Shift+X</kbd> 或双击 <kbd>Esc</kbd> 紧急停止任务
                    </div>
                  </div>
                </section>
              )}

              {tab === "safety" && (
                <section className="st-section">
                  <h2>安全与高级选项</h2>

                  <div className="st-field">
                    <label>操作确认策略</label>
                    <select
                      value={policy}
                      onChange={(e) => setPolicy(e.target.value as ClientSettings["policy"])}
                    >
                      <option value="strict">strict — 按键、输入和点击逐次确认</option>
                      <option value="balanced">balanced — 普通操作自动执行，敏感操作需确认</option>
                      <option value="permissive">permissive — 宽松模式</option>
                      <option value="guide">guide — 只读指导模式（仅画标注不操控）</option>
                    </select>
                  </div>

                  <div className="st-toggles">
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={takeoverGuard}
                        onChange={(e) => setTakeoverGuard(e.target.checked)}
                      />
                      <span>物理鼠标接管硬让权（你一碰鼠标立刻暂停，绝不自动抢回）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={focusGuard}
                        onChange={(e) => setFocusGuard(e.target.checked)}
                      />
                      <span>前台焦点保护（阻止误将文字输入到 OpenSkydive 自身窗口）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={autoOverlay}
                        onChange={(e) => setAutoOverlay(e.target.checked)}
                      />
                      <span>屏幕透明穿透高亮标注（自动标出点击与拖拽落点）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={visionOnly}
                        onChange={(e) => setVisionOnly(e.target.checked)}
                      />
                      <span>纯视觉控制（只看画面，关闭系统启动、控件标签和本地快指令）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        disabled={visionOnly}
                        checked={localFastCommands}
                        onChange={(e) => setLocalFastCommands(e.target.checked)}
                      />
                      <span>L0 零截图本地快指令（滚屏/快捷键/标注等高频指令毫秒级直出）</span>
                    </label>
                    <label className="st-toggle">
                      <input
                        type="checkbox"
                        checked={recordTrajectory}
                        onChange={(e) => setRecordTrajectory(e.target.checked)}
                      />
                      <span>本地录制 norm1000 轨迹数据（用于模型训练反哺）</span>
                    </label>
                  </div>

                  <div className="st-field">
                    <label>额外焦点保护窗口关键词（逗号分隔，可选）</label>
                    <input
                      value={focusGuardWindows}
                      onChange={(e) => setFocusGuardWindows(e.target.value)}
                      placeholder="例如：1Password, Keepass（留空仅保护 OpenSkydive）"
                    />
                  </div>
                </section>
              )}
            </>
          )}
        </main>
      </div>

      <footer className="st-footer">
        <span className={`st-save-msg ${saveErr ? "err" : ""}`}>{saveMsg}</span>
        <div className="st-footer-btns">
          <button
            type="button"
            className="st-btn ghost"
            onClick={() => window.skydiveShell?.closeSettings()}
          >
            关闭
          </button>
          <button
            type="button"
            className="st-btn primary"
            onClick={handleSave}
            disabled={saving || loading}
          >
            {saving ? "保存中..." : "保存并生效"}
          </button>
        </div>
      </footer>
    </div>
  );
}
