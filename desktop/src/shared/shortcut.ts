export const isMac = typeof navigator !== "undefined" && /^Mac/.test(navigator.platform);

/** Writes a global shortcut the way this system's own menus do. */
export const shortcut = (key: string) => isMac ? `⇧⌘${key}` : `Ctrl+Shift+${key}`;
