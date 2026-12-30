// Run with node --experimental-strip-types desktop/tests/api-setup.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  API_SERVICES, checkApi, connectionDraft, modelCheckNotice, ownApi, pickModel, serviceForKey, serviceOf, settingsPatch,
  supportsSplitTools,
} from "../src/shared/connection.ts";

const read = path => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
const saved = { provider: "openai", effective_base_url: "https://api.openai.com/v1", effective_model: "gpt-6-luna",
  gateway_url: "", gateway_profile: "auto", policy: "balanced", voice_input: "off", has_api_key: false };
const draftFor = (id, fields = {}) => {
  const service = API_SERVICES.find(item => item.id === id);
  return { ...connectionDraft(saved), provider: service.provider, baseUrl: service.url, model: service.models[0],
    output: service.output || "tools", apiKey: service.local ? "" : "test-key", ...fields };
};
function server(replies) {
  const sent = [];
  return { sent, post: async (path, body) => { sent.push({ path, ...body }); return replies[path]; } };
}
const list = (models, extra = {}) => ({ ok: true, status: 200, latency_ms: 3, models, ...extra });

test("a service and a key are enough to save a direct connection", () => {
  for (const service of API_SERVICES) {
    const patch = settingsPatch(draftFor(service.id), saved);
    assert.equal(patch.provider, service.provider);
    assert.equal(patch.base_url, service.url);
    assert.equal(patch.model, service.models[0]);
    assert.equal(patch.gateway_url, "");
    // Flash defaults to Compact. OpenRouter retains plain JSON.
    if (["openai", "deepseek"].includes(service.provider))
      assert.equal(patch.openai_tool_calling, !["deepseek", "openrouter"].includes(service.id));
    if (service.id === "deepseek") assert.equal(patch.openai_json_format, "compact");
    assert.equal(serviceOf({ provider: service.provider, baseUrl: `${service.url}/` }), service);
  }
  assert.equal(serviceOf({ provider: "openai", baseUrl: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1" }).id, "qwen");
  assert.equal(serviceOf({ provider: "openai", baseUrl: "https://example.com/v1" }), undefined);
});

test("split tools round-trip and use the selected Flash codec in the picture check", async () => {
  const draft = draftFor("deepseek", { output: "split_tools" });
  const patch = settingsPatch(draft, saved);
  const restored = connectionDraft({ ...saved, ...patch, effective_model: patch.model, effective_base_url: patch.base_url });
  assert.equal(restored.output, "split_tools");
  assert.equal(supportsSplitTools(restored), true);
  assert.equal(patch.openai_tool_calling, true);
  assert.equal(patch.openai_json_format, "split_tools");
  const { sent, post } = server({ "provider/test": list([draft.model]), "provider/try": { ok: true, latency_ms: 1 } });
  const { notice } = await checkApi(draft, saved, post);
  assert.equal(notice.ok, true);
  assert.deepEqual([sent[1].openai_tool_calling, sent[1].openai_json_format], [true, "split_tools"]);
  for (const output of ["tools", "compact"]) {
    const rollback = settingsPatch({ ...draft, output }, saved);
    assert.deepEqual([rollback.openai_tool_calling, rollback.openai_json_format],
      output === "tools" ? [true, "pixel"] : [false, "compact"]);
  }
  for (const fields of [{ model: "other" }, { baseUrl: "https://example.org/v1" },
    { baseUrl: "http://api.deepseek.com" }, { baseUrl: "https://api.deepseek.com/v1/other" }]) {
    const other = { ...draft, ...fields };
    assert.equal(supportsSplitTools(other), false);
    assert.throws(() => settingsPatch(other, saved), /official DeepSeek Flash/);
    const probe = server({ "provider/test": list([other.model]) });
    assert.equal((await checkApi(other, saved, probe.post)).notice.ok, false);
    assert.ok(probe.sent.every(item => item.path !== "provider/try"));
  }
});

test("a saved Flash format remains inactive when switching protocols", async () => {
  const split = settingsPatch(draftFor("deepseek", { output: "split_tools" }), saved);
  for (const id of ["gemini", "anthropic"]) {
    const other = settingsPatch(draftFor(id), { ...saved, ...split });
    const reloaded = { ...saved, ...split, ...other, effective_model: other.model, effective_base_url: other.base_url };
    const draft = connectionDraft(reloaded);
    assert.notEqual(draft.output, "split_tools");
    const { sent, post } = server({ "provider/test": list([draft.model]), "provider/try": { ok: true, latency_ms: 1 } });
    assert.equal((await checkApi(draft, reloaded, post)).notice.ok, true);
    assert.equal(sent[1].provider, id);
    assert.equal("openai_json_format" in sent[1], false);
  }
});

test("the daemon defaults match the first suggestion of each service", () => {
  const config = readFileSync(new URL("../../openskydive/config.py", import.meta.url), "utf8");
  for (const id of ["openai", "anthropic", "gemini", "deepseek"]) {
    const model = config.match(new RegExp(`"${id}": \\{\\s+"model": "([^"]+)"`))[1];
    assert.equal(model, API_SERVICES.find(service => service.id === id).models[0]);
  }
});

test("Other starts blank or from the user's own address, never from another service", () => {
  assert.deepEqual(ownApi(saved), { baseUrl: "", model: "" });
  assert.deepEqual(ownApi({ ...saved, provider: "codex", effective_base_url: "" }), { baseUrl: "", model: "" });
  const own = ownApi({ ...saved, provider: "anthropic", effective_base_url: "https://models.example.com", effective_model: "custom" });
  assert.deepEqual([own.provider, own.baseUrl, own.model], ["anthropic", "https://models.example.com", "custom"]);
});

test("only a prefix that one service owns can select it", () => {
  const owner = key => serviceForKey(key)?.id;
  assert.equal(owner(" sk-ant-api03-x"), "anthropic");
  assert.equal(owner("sk-or-v1-x"), "openrouter");
  assert.equal(owner("sk-proj-x"), "openai");
  assert.equal(owner("AIzaSyX"), "gemini");
  assert.equal(owner("sk-1234567890"), undefined);
});

test("every service has a key page and pages cannot name another address", () => {
  const main = read("electron/main.cjs");
  const pages = main.slice(main.indexOf("const KEY_PAGES"), main.indexOf("};", main.indexOf("const KEY_PAGES")));
  for (const { id, intl } of API_SERVICES) {
    assert.match(pages, new RegExp(`"?${id}"?: "https://`));
    if (intl) assert.match(pages, new RegExp(`"${id}-intl": "https://`));
  }
  assert.match(main, /Object\.hasOwn\(KEY_PAGES, service\)/);
});

test("the account's model list replaces a suggestion it doesn't have", () => {
  const openai = API_SERVICES.find(service => service.id === "openai");
  const ollama = API_SERVICES.find(service => service.id === "ollama");
  assert.equal(pickModel(openai, "gpt-6-luna", ["gpt-6.1-terra", "text-only"]), "gpt-6.1-terra");
  assert.equal(pickModel(openai, "my-model", ["my-model", "gpt-6-luna"]), "my-model");
  assert.equal(pickModel(openai, "gpt-6-luna", ["text-only"]), "gpt-6-luna");
  assert.equal(pickModel(ollama, "qwen3-vl:8b", ["llama3:8b", "qwen2.5vl:7b"]), "qwen2.5vl:7b");
  assert.equal(pickModel(undefined, "custom", ["other"]), "custom");
});

test("a check lists models first, then tries the model it will save", async () => {
  const { sent, post } = server({ "provider/test": list(["claude-opus-5-6"]), "provider/try": { ok: true, latency_ms: 1840 } });
  const result = await checkApi(draftFor("anthropic"), saved, post);
  assert.deepEqual(sent.map(item => item.path), ["provider/test", "provider/try"]);
  assert.equal(sent[1].model, "claude-opus-5-6");
  assert.equal(result.model, "claude-opus-5-6");
  assert.equal(result.notice.ok, true);
  assert.match(result.notice.text, /1\.8 s/);
});

test("a check stops before a billed request when the answer is already known", async () => {
  const check = async (draft, reply, settings = saved) => {
    const { sent, post } = server({ "provider/test": reply, "provider/try": { ok: true, latency_ms: 1 } });
    return { ...await checkApi(draft, settings, post), sent: sent.map(item => item.path) };
  };
  const refused = { ok: false, status: 401, models: [], latency_ms: 1 };
  const missing = await check(draftFor("openai", { apiKey: "" }), refused);
  assert.deepEqual([missing.notice.ok, missing.sent], [false, ["provider/test"]]);
  assert.match(missing.notice.text, /Paste your API key/);
  const expired = await check(draftFor("openai", { apiKey: "" }), refused, { ...saved, has_api_key: true });
  assert.match(expired.notice.text, /OpenAI rejected the key/);
  // The daemon can use a key from an environment variable that the form doesn't know about.
  assert.equal((await check(draftFor("anthropic", { apiKey: "" }), list(["claude-sonnet-5-6"]))).notice.ok, true);

  const denied = await check(draftFor("openai"), refused);
  assert.deepEqual(denied.sent, ["provider/test"]);
  assert.match(denied.notice.text, /OpenAI rejected the key/);
  const offline = await check(draftFor("ollama"), { ok: false, status: 0, models: [], latency_ms: 1 });
  assert.match(offline.notice.text, /Ollama isn't running/);
  const untrusted = await check(draftFor("deepseek"), { ok: false, status: 0, reason: "certificate", models: [], latency_ms: 1 });
  assert.match(untrusted.notice.text, /certificate of DeepSeek/);
  const absent = await check(draftFor("ollama"), list(["llama3:8b"]));
  assert.match(absent.notice.text, /ollama pull qwen3-vl:8b/);
  const blind = await check(draftFor("openrouter"), list(["anthropic/claude-sonnet-5.6"],
    { advertised: { "anthropic/claude-sonnet-5.6": { vision: false } } }));
  assert.match(blind.notice.text, /doesn't list image input/);
  for (const result of [denied, offline, untrusted, absent, blind]) assert.deepEqual([result.notice.ok, result.sent.length], [false, 1]);
});

test("a service without a model list is still checked with a real answer", async () => {
  const { sent, post } = server({ "provider/test": { ok: false, status: 404, models: [], latency_ms: 1 },
    "provider/try": { ok: false, reason: "missed", latency_ms: 900 } });
  const draft = draftFor("openai", { baseUrl: "https://example.com/v1", model: "custom", output: "normalized" });
  const { notice } = await checkApi(draft, saved, post);
  assert.deepEqual([sent[1].openai_tool_calling, sent[1].openai_json_format], [false, "normalized"]);
  assert.equal(notice.ok, false);
  assert.match(notice.text, /didn't click the right button/);
  assert.match(modelCheckNotice({ ok: false, reason: "key", latency_ms: 1 }, draft).text, /^example\.com rejected the key/);
});

test("every failure category from the daemon has its own advice", () => {
  const source = readFileSync(new URL("../../openskydive/providers/check.py", import.meta.url), "utf8");
  const reasons = new Set([...source.matchAll(/"(key|credit|model|limit|timeout|certificate|network|no_key|reply|service|rejected|missed)"/g)].map(m => m[1]));
  assert.equal(reasons.size, 12);
  const draft = draftFor("gemini");
  const texts = [...reasons].map(reason => modelCheckNotice({ ok: false, reason, latency_ms: 1 }, draft).text);
  assert.equal(new Set(texts).size, reasons.size);
  assert.ok(!texts.includes(modelCheckNotice({ ok: false, reason: "new", latency_ms: 1 }, draft).text));
});
