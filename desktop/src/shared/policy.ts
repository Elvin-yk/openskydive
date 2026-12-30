import { t } from "./i18n.ts";
import type { SafetyPolicy } from "./types";

/** The everyday permissions, in the order that Settings, the setup guide, the HUD and the menus show them. */
export const POLICIES: { id: SafetyPolicy; name: string; detail: string }[] = [
  { id: "guide", name: t("Just show me"), detail: t("It circles the spot and you click. Good for a first try.") },
  { id: "strict", name: t("Ask every step"), detail: t("It asks before each click, key press and text entry.") },
  // "Go ahead" is the direct-operation mode: it runs the desktop with no
  // confirmations or guardrails, backed by the backend's explicit "off" policy.
  { id: "off", name: t("Go ahead"), detail: t("It acts directly on the desktop with no confirmations, blocking, pauses, focus protection or loop protection.") },
];

/** Set only in Advanced settings. Other places show these but never offer them. */
const ADVANCED: Partial<Record<SafetyPolicy, string>> = {
  permissive: t("Works automatically"),
  balanced: t("Ask before sensitive steps"),
};

export const isEverydayPolicy = (id: unknown): id is SafetyPolicy => POLICIES.some(policy => policy.id === id);
export const policyName = (id: SafetyPolicy) => POLICIES.find(policy => policy.id === id)?.name ?? ADVANCED[id] ?? id;

/** What the orb and tray menus list. An advanced choice appears as a checked row that can't be selected. */
export function policyMenu(current: SafetyPolicy, locked: boolean): PolicyMenu {
  const items = POLICIES.map(({ id, name }) => ({ id, name, checked: id === current, enabled: !locked }));
  return {
    locked,
    items: isEverydayPolicy(current) ? items
      : [...items, { id: current, name: policyName(current), checked: true, enabled: false }],
  };
}

export type PolicyMenu = {
  locked: boolean;
  items: { id: SafetyPolicy; name: string; checked: boolean; enabled: boolean }[];
};
