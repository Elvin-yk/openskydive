import zhCN from "../../locales/zh-CN.json" with { type: "json" };

/** Add a language here and in desktop/locales. The Electron menus read the same files. */
export const LANGUAGES: Record<string, string> = { en: "English", "zh-CN": "简体中文" };
const catalogs: Record<string, Record<string, string>> = { "zh-CN": zhCN };

const page = typeof document === "undefined" ? null : document;
const base = (tag: string) => tag.toLowerCase().split(/[-_]/)[0];

export function resolveUiLanguage(tag?: string | null): string {
  if (!tag) return "en";
  if (tag in LANGUAGES) return tag;
  return Object.keys(LANGUAGES).find((id) => base(id) === base(tag)) ?? "en";
}

export function defaultVoiceLanguage(uiLang?: string | null): string {
  if (!uiLang) return "";
  const tag = base(uiLang);
  return tag === "zh" ? "zh" : tag === "en" ? "en" : "";
}

export function resolveVoiceLanguage(setting?: string | null, shellLang?: string | null): string {
  const saved = (setting || "").trim();
  if (saved === "auto") return "auto";
  if (saved) return saved;
  return defaultVoiceLanguage(shellLang);
}

// The shell resolves the saved choice or the system language before the page loads.
export const SHELL_LANGUAGE = page ? window.skydiveShell?.language ?? "" : "";
export const UI_LANGUAGE = page ? resolveUiLanguage(window.skydiveShell?.language ?? navigator.language) : "en";
const language = UI_LANGUAGE;
const messages = catalogs[language] ?? {};

/** The English text is the key. A message without a translation stays in English. */
export function t(text: string, values: Record<string, unknown> = {}): string {
  return (messages[text] ?? text).replace(/\{(\w+)\}/g, (match, name) =>
    !(name in values) ? match : values[name] === false ? "" : String(values[name] ?? ""));
}

/** Join complete sentences. Chinese puts no space after a full stop. */
export function sentences(...parts: string[]): string {
  return parts.filter(Boolean).join(language.startsWith("zh") ? "" : " ");
}

export function listOf(items: string[]): string {
  return new Intl.ListFormat(language, { type: "conjunction" }).format(items);
}

if (page) {
  page.documentElement.lang = language;
  page.title = t(page.title);
}
