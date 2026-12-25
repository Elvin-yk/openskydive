import zhCN from "../../locales/zh-CN.json" with { type: "json" };

/** Add a language here and in desktop/locales. The Electron menus read the same files. */
export const LANGUAGES: Record<string, string> = { en: "English", "zh-CN": "简体中文" };
const catalogs: Record<string, Record<string, string>> = { "zh-CN": zhCN };

const page = typeof document === "undefined" ? null : document;
// The shell resolves the saved choice or the system language before the page loads.
const requested = page ? window.skydiveShell?.language ?? navigator.language : "en";
const language = requested in LANGUAGES ? requested : "en";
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
