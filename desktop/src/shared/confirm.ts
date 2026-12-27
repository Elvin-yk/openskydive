import { sentences, t } from "./i18n.ts";
import type { ConfirmRequest } from "./types";

// What could go wrong, in place of the rule's category name.
const RISKS: Record<string, string> = {
  destructive: t("This may delete or lose something for good."),
  external: t("This may send or publish something to other people."),
  financial: t("This may spend money."),
  system: t("This may change or interrupt your computer."),
  sensitive_app: t("The app in front may hold sensitive information."),
  strict: t("You chose to be asked at every step."),
};
const PLAIN = new Set([...Object.keys(RISKS), "model_request", "misalignment", "other"]);

/** Says what an ordinary step does. Anything this doesn't recognize keeps the service's own words. */
export function confirmAction({ action, category, describe }: ConfirmRequest): string {
  if (!PLAIN.has(category)) return describe;
  const { type, label, text, keys, button, click_count: count } = action;
  const single = (button ?? "left") === "left" && (count ?? 1) === 1;
  if (typeof label === "string" && label && describe.endsWith(` — ${label}`)) {
    if (type === "click" && single) return t("Click “{label}”", { label });
    if (type === "double_click") return t("Double-click “{label}”", { label });
    if (type === "right_click") return t("Right-click “{label}”", { label });
  }
  if (type === "type" && typeof text === "string" && describe.startsWith('type "')) return t("Type “{text}”", { text });
  if (type === "key" && describe === `press ${keys}`) return t("Press {keys}", { keys });
  if (type === "open_app" && describe === `open "${text}"`) return t("Open “{text}”", { text });
  return describe;
}

/** Says why it asks. Details that only the service knows, such as the word it reacted to, always stay. */
export function confirmReason({ category, reason }: ConfirmRequest): string {
  const risk = RISKS[category];
  if (!risk || /^Strict policy: /.test(reason)) return risk ?? reason;
  const word = /^This [a-z ]+ looks [a-z]+ \((.+)\); confirm before continuing\.$/.exec(reason)?.[1];
  return sentences(risk, word ? t("It mentions “{word}”.", { word }) : reason);
}
