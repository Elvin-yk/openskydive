// Run with node --experimental-strip-types desktop/tests/remote-visibility.test.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import { DaemonClient } from "../src/shared/client.ts";

const main = readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
const require = createRequire(import.meta.url);
const bounds = { x: 0, y: 0, width: 1920, height: 1080 };
const noop = () => {};

// Exercise the actual IPC handlers without starting Electron or capturing pixels.
function desktop(hud, settings) {
  const ipcMain = new EventEmitter();
  ipcMain.handle = (name, handler) => { ipcMain[name] = handler; };
  class Window extends EventEmitter {
    webContents = Object.assign(new EventEmitter(), { send: noop, setWindowOpenHandler: noop });
    visible = false;
    focused = false;
    protected = false;
    removeMenu = noop;
    setIgnoreMouseEvents = noop;
    setVisibleOnAllWorkspaces = noop;
    setAlwaysOnTop = noop;
    isAlwaysOnTop = () => true;
    isDestroyed = () => false;
    isVisible = () => this.visible;
    isFocused = () => this.focused;
    blur = () => { this.focused = false; };
    focus = () => { this.focused = true; };
    show = () => { this.visible = true; };
    showInactive = this.show;
    hide = () => { this.focused = this.visible = false; };
    setContentProtection = (value) => { this.protected = value; };
    setBounds = (value) => { this.bounds = value; };
    loadURL = () => { this.emit("ready-to-show"); };
  }
  const electron = {
    app: { requestSingleInstanceLock: () => false, quit: noop },
    BrowserWindow: Window, ipcMain, nativeImage: { createFromBuffer: noop },
    screen: { getPrimaryDisplay: () => ({ bounds, workArea: { ...bounds, height: 1032 } }) },
  };
  const env = { OPENSKYDIVE_HUD_ALLOW_CAPTURE: hud, OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE: settings };
  const windows = vm.runInNewContext(main + `
    uiBaseUrl = "http://localhost";
    setupIpc();
    createOverlayWindow(uiBaseUrl);
    createHudWindow(uiBaseUrl);
    ({ hudWin, overlayWin, get settingsWin() { return settingsWin; } });
  `, {
    process: { platform: "win32", env }, Buffer, __dirname: ".", setTimeout, clearTimeout,
    require: (name) => name === "electron" ? electron : require(name),
  });
  const timeline = [];
  const client = new DaemonClient("", "", {
    onOverlay: (payload) => ipcMain.emit("overlay:push", {}, payload),
    onTimeline: (item) => timeline.push(item),
    onSnapshot: noop, onStatusPatch: noop, onConfirmRequest: noop,
  });
  const event = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  return { windows, ipcMain, client, event, timeline };
}

test("sharing settings requires both switches and hides the draft on handoff", async () => {
  for (const [hud, settings] of [["0", "0"], ["0", "1"], ["1", "0"], ["1", "1"]]) {
    const { windows, ipcMain } = desktop(hud, settings);
    const shared = hud === "1" && settings === "1";
    assert.equal(ipcMain["skydive:config"]().shareSettings, shared);
    assert.equal(!!windows.settingsWin, shared);
    if (!shared) ipcMain.emit("settings:open");
    const draft = windows.settingsWin;
    assert.equal(draft.protected, !shared);
    assert.equal(windows.hudWin.protected, hud !== "1");
    if (!shared) continue;
    windows.hudWin.focus();
    assert.equal(await ipcMain["hud:yield-focus"]({ sender: windows.hudWin.webContents }), true);
    assert.equal(draft.visible, false);
    assert.equal(windows.settingsWin, draft);
    assert.equal(windows.hudWin.visible, true);
    assert.equal(windows.hudWin.focused, false);
  }
});

test("Guide keeps the taskbar marker through done and idle until its timer expires", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { event, client, windows: { overlayWin } } = desktop("1", "1");
  event("annotation", { annotation: { ttl_ms: 4000, norm: { x: 453, y: 978 } } });
  event("done", { reason: "preview_only" });
  t.mock.timers.tick(8);
  event("state", { state: "idle", status: "done" });
  client.handleMessage({ type: "snapshot", data: { status: { state: "idle" }, settings: {} } });
  t.mock.timers.tick(3900);
  assert.equal(overlayWin.visible, true);
  assert.equal(overlayWin.bounds.height, 1080);
  t.mock.timers.tick(400);
  assert.equal(overlayWin.visible, false);
});

test("stop, another task, protection errors and explicit clear remove stale markers", () => {
  const { event, client, timeline, windows: { overlayWin } } = desktop("1", "1");
  for (const dismiss of [
    () => client.stop(),
    () => event("state", { state: "running", session_id: "next", task: "mark" }),
    () => event("state", { state: "idle", status: "cancelled" }),
    () => event("annotation_clear", {}),
    () => event("error", { code: "protected_document" }),
  ]) {
    event("annotation", { annotation: { ttl_ms: 4000 } });
    assert.equal(overlayWin.visible, true);
    dismiss();
    assert.equal(overlayWin.visible, false);
  }
  assert.equal(timeline.at(-1).code, "protected_document");
  assert.match(timeline.at(-1).text, /配置文件/);
  event("error", { code: "protected_screen", reason: "client_window" });
  assert.match(timeline.at(-1).text, /目标窗口/);
  event("error", { code: "protected_screen", reason: "protected_title" });
  assert.match(timeline.at(-1).text, /受保护/);
});
