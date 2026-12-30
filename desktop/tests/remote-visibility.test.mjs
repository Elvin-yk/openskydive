// Run with node --experimental-strip-types desktop/tests/remote-visibility.test.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import vm from "node:vm";
import { DaemonClient } from "../src/shared/client.ts";
import { isEverydayPolicy, policyMenu } from "../src/shared/policy.ts";

const desktopDir = fileURLToPath(new URL("../", import.meta.url));
const main = readFileSync(join(desktopDir, "electron", "main.cjs"), "utf8");
const require = createRequire(import.meta.url);
const bounds = { x: 0, y: 0, width: 1920, height: 1080 };
const noop = () => {};

// Exercise the actual IPC handlers without starting Electron or capturing pixels.
function desktop(hud, settings, { env: overrides, localFile, packaged = false, files = [], focus, spawned = false, platform = "win32", saved = {} } = {}) {
  const ipcMain = new EventEmitter();
  ipcMain.handle = (name, handler) => { ipcMain[name] = handler; };
  class Window extends EventEmitter {
    webContents = Object.assign(new EventEmitter(), { send: noop, setWindowOpenHandler: noop });
    visible = false;
    focused = false;
    focusable = true;
    protected = false;
    constructor(options) { super(); this.options = options; }
    removeMenu = noop;
    setIgnoreMouseEvents = noop;
    setVisibleOnAllWorkspaces = noop;
    level = "floating";
    setAlwaysOnTop = (on, level) => { this.level = on && level; };
    isAlwaysOnTop = () => Boolean(this.level);
    isDestroyed = () => false;
    isVisible = () => this.visible;
    isMinimized = () => false;
    isFocused = () => this.focused;
    setFocusable = (value) => { this.focusable = value; };
    getNativeWindowHandle = () => Buffer.from([27, 0, 0, 0, 0, 0, 0, 0]);
    blur = () => { this.focused = false; this.emit("blur"); };
    focus = () => { this.focused = this.focusable; };
    show = () => { this.visible = true; };
    showInactive = () => { this.visible = true; this.emit("show"); };
    hide = () => { this.focused = this.visible = false; this.emit("hide"); };
    setContentProtection = (value) => { this.protected = value; };
    isContentProtected = () => this.protected;
    setBounds = (value) => { this.bounds = value; };
    loadURL = () => { this.emit("ready-to-show"); };
  }
  const menus = [];
  const errors = [];
  const tray = { menu: null };
  const shortcuts = new Map();
  const electron = {
    globalShortcut: {
      register(key, handler) {
        if (shortcuts.has(key)) return false;
        shortcuts.set(key, handler);
        return true;
      },
      unregister: key => shortcuts.delete(key),
    },
    Tray: class { setToolTip = (tip) => { tray.tip = tip; }; on = noop; setContextMenu = () => { tray.menu = menus.at(-1); }; },
    dialog: { showErrorBox: (_title, message) => errors.push(message) },
    Menu: { buildFromTemplate: (template) => { menus.push(template); return { popup: noop }; } },
    app: { isPackaged: packaged, requestSingleInstanceLock: () => false, quit: noop, getPath: (name) => name },
    BrowserWindow: Window, ipcMain, nativeImage: { createFromBuffer: noop },
    screen: {
      getPrimaryDisplay: () => ({ bounds, workArea: { ...bounds, height: 1032 } }),
      getDisplayNearestPoint: () => ({ bounds, workArea: { ...bounds, height: 1032 } }),
    },
  };
  const env = { OPENSKYDIVE_HUD_ALLOW_CAPTURE: hud, OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE: settings, ...overrides };
  const windows = vm.runInNewContext(main + `
    uiBaseUrl = "http://localhost";
    setupIpc();
    daemonProc = ${spawned ? "{ pid: 78 }" : "null"};
    configureCaptureVisibility();
    createOverlayWindow(uiBaseUrl);
    createHudWindow(uiBaseUrl);
    ({ buildTrayMenu, createSystemTray, hudWin, overlayWin, openWelcomeWindow, get welcomeWin() { return welcomeWin; }, showAndFocusInput, triggerVoiceInput, resolvePythonExecutable, VITE_DEV_URL,
       get settingsWin() { return settingsWin; } });
  `, {
    process: { platform, pid: 77, resourcesPath: "App Files", env }, Buffer, __dirname: join(desktopDir, "electron"), Date, setTimeout, clearTimeout,
    require: (name) => {
      if (name === "electron") return electron;
      if (name === "node:child_process") return {
        execFileSync: (_file, args) => JSON.stringify(focus?.(args.slice(1)) ?? null),
        execFile: (_file, args, options, done) => {
          assert.equal(options.windowsHide, true);
          const result = focus ? focus(args.slice(1)) : { hwnd: 12, pid: 82 };
          Promise.resolve(result).then((value) => done(null, JSON.stringify(value)), done);
        },
      };
      if (name === "node:fs") return {
        ...require(name),
        existsSync: (file) => files.includes(file),
        writeFileSync(file, text) {
          assert.equal(file, join("userData", "remote-visibility"));
          if (saved.readOnly) throw new Error("Read-only folder");
          saved.text = text;
        },
        readFileSync(file) {
          if (file === join("userData", "remote-visibility")) {
            if (saved.text === undefined) throw Object.assign(new Error("Nothing saved"), { code: "ENOENT" });
            return saved.text;
          }
          assert.match(file, /[\\/]\.env\.local$/);
          if (localFile === undefined) throw Object.assign(new Error("No local profile"), { code: "ENOENT" });
          return localFile;
        },
      };
      return require(name);
    },
  });
  const timeline = [];
  const client = new DaemonClient("", "", {
    onOverlay: (payload) => ipcMain.emit("overlay:push", {}, payload),
    onHudDodge: (point) => ipcMain.emit("hud:dodge-point", {}, point),
    onTimeline: (item) => timeline.push(item),
    onSnapshot: noop, onStatusPatch: noop, onConfirmRequest: noop,
  });
  const event = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  return { windows, ipcMain, client, event, timeline, env, menus, errors, screen: electron.screen, tray, shortcuts };
}

test("focus handoff restores a recorded target best-effort and never blocks desktop submits", async () => {
  const calls = [];
  const typed = { hwnd: 88, pid: 14 };
  let current = typed;
  const { windows, ipcMain } = desktop(null, null, { focus: (args) => {
    calls.push([...args]);
    if (args[0] === "handoff") windows.hudWin.blur();
    return current;
  } });
  const sender = windows.hudWin.webContents;
  const handoff = review => ipcMain["hud:yield-focus"]({ sender }, review);
  // No target recorded (desktop/taskbar foreground): submission is allowed.
  assert.equal(await handoff(true), true);
  assert.deepEqual(calls, []);
  windows.showAndFocusInput();
  assert.ok(await handoff(false));
  assert.equal(windows.hudWin.isFocused(), false);
  assert.equal(current, typed);
  assert.deepEqual(calls, [
    ["active", "77"], ["handoff", "77", "27", "88", "14"],
  ]);
  windows.hudWin.focus();
  assert.equal(await handoff(true), true);
  assert.equal(windows.hudWin.isFocused(), false);
  current = { hwnd: 21, pid: 66 };
  windows.hudWin.focus();
  ipcMain.emit("hud:release-focus", { sender });
  assert.equal(windows.hudWin.isFocused(), false);
})

test("approval buttons cannot activate the orb, and only an explicit edit restores focus", async () => {
  const calls = [];
  const { windows, ipcMain } = desktop(null, null, { focus(args) {
    calls.push([...args]);
    if (args[0] === "handoff") windows.hudWin.blur();
    return { hwnd: 80, pid: 42 };
  } });
  const win = windows.hudWin;
  const event = { sender: win.webContents };
  windows.triggerVoiceInput();
  ipcMain.emit("hud:keyboard-approval", event, "key1");
  assert.equal(win.focusable, false);
  win.focus();
  assert.equal(win.isFocused(), false);
  assert.equal(await ipcMain["hud:yield-focus"](event, false, "key1"), true);
  assert.deepEqual(calls, [["handoff", "77", "27"]]);
  ipcMain.emit("hud:edit-approval", event, "stale");
  assert.equal(win.isFocused(), false);
  ipcMain.emit("hud:edit-approval", event, "key1");
  assert.equal(win.isFocused(), true);
  win.blur();
  assert.equal(win.focusable, false);
  ipcMain.emit("hud:keyboard-approval", event, null);
  assert.equal(win.focusable, true);
  assert.equal(calls.length, 2);
});

const allowKey = "Control+Shift+Y";
const denyKey = "Control+Shift+N";

function approvalFixture(focus) {
  const { windows, ipcMain, shortcuts } = desktop(null, null, { focus });
  const win = windows.hudWin;
  const messages = [];
  win.webContents.send = (type, ...args) => {
    if (type === "hud:approval-shortcut") messages.push(args);
  };
  const prompt = (id, enabled = true, sender = win.webContents) =>
    ipcMain.emit("hud:keyboard-approval", { sender }, id, enabled);
  return { windows, win, shortcuts, messages, prompt, ipcMain };
}

test("global decisions only apply to the visible prompt and wait for key release", async () => {
  let release;
  const { win, windows, shortcuts, messages, prompt, ipcMain } = approvalFixture(args => {
    assert.deepEqual([...args], ["released"]);
    return new Promise(resolve => { release = resolve; });
  });
  prompt("forged", true, windows.overlayWin.webContents);
  assert.equal(win.focusable, true);
  assert.equal(shortcuts.size, 0);
  prompt("first");
  assert.deepEqual([...shortcuts.keys()], [allowKey, denyKey]);
  const stale = shortcuts.get(allowKey);
  const first = stale();
  await stale(); // auto-repeat during the same key press
  assert.equal(await ipcMain["hud:yield-focus"]({ sender: win.webContents }, false, "first"), false);
  assert.deepEqual(messages, [["first", "ready"]]);
  prompt("second");
  release(true);
  await first;
  await stale();
  assert.deepEqual(messages, [["first", "ready"], ["second", "ready"]]);
  const second = shortcuts.get(allowKey)();
  release(true);
  await second;
  assert.deepEqual(messages.at(-1), ["second", "allow"]);
  prompt(null);
  assert.equal(shortcuts.size, 0);
  assert.ok(win.focusable && !win.focused);
});

test("denial or hiding the orb cancels any approval still waiting for release", async () => {
  for (const cancel of ["deny", "hide", "focus", "reload", "crash", "closed"]) {
    let release;
    const { win, windows, shortcuts, messages, prompt } = approvalFixture(([command]) =>
      command === "released" ? new Promise(resolve => { release = resolve; }) : null);
    prompt("a");
    const pending = shortcuts.get(allowKey)();
    if (cancel === "deny") await shortcuts.get(denyKey)();
    if (cancel === "hide") win.hide();
    if (cancel === "focus") windows.showAndFocusInput();
    if (cancel === "reload") win.webContents.emit("did-start-loading");
    if (cancel === "crash") win.webContents.emit("render-process-gone");
    if (cancel === "closed") win.emit("closed");
    assert.equal(shortcuts.size, 0);
    if (cancel === "hide") win.showInactive();
    if (cancel === "focus") win.blur();
    if (cancel === "hide" || cancel === "focus") assert.equal(shortcuts.size, 2);
    release(true);
    await pending;
    assert.equal(messages.some(([, action]) => action === "allow"), false);
    if (cancel === "deny") assert.deepEqual(messages.at(-1), ["a", "deny"]);
  }
});

test("unavailable shortcuts, held keys and spoken replacement leave only the buttons", async () => {
  const { shortcuts, messages, prompt, win } = approvalFixture(() => false);
  shortcuts.set(denyKey, noop);
  prompt("a");
  assert.deepEqual([...shortcuts], [[denyKey, noop]]);
  assert.deepEqual(messages.at(-1), ["a", "unavailable"]);
  assert.equal(win.focusable, false);
  shortcuts.delete(denyKey);
  prompt("b");
  await shortcuts.get(allowKey)();
  assert.deepEqual(messages.at(-1), ["b", "held"]);
  assert.equal(shortcuts.size, 0);
  prompt("replace", false);
  assert.equal(shortcuts.size, 0);
  assert.equal(win.focusable, false);
  prompt(null);
  assert.ok(win.focusable && !win.focused);
});

test("a failed, changed or superseded shortcut handoff cannot approve the action", async () => {
  for (const outcome of ["lost", "changed", "superseded", "ok"]) {
    const target = { hwnd: 80, pid: 42 };
    const { windows, ipcMain } = desktop(null, null, { focus(args) {
      if (args[0] === "active") return target;
      windows.hudWin.blur();
      if (outcome === "superseded") ipcMain.emit("hud:keyboard-approval", event, "next");
      return outcome === "lost" ? null : outcome === "changed" ? { ...target, pid: 72 } : target;
    } });
    const event = { sender: windows.hudWin.webContents };
    ipcMain.emit("hud:keyboard-approval", event, "key1");
    windows.showAndFocusInput();
    assert.equal(await ipcMain["hud:yield-focus"](event, false, "stale"), false);
    assert.equal(await ipcMain["hud:yield-focus"](event, false, "key1"), outcome === "ok");
  }
});

test("macOS covers the whole display, keeps the user's app active and shows a current menu", async () => {
  const { windows, ipcMain, tray } = desktop(null, "1", { platform: "darwin" });
  const { hudWin, overlayWin } = windows;
  assert.equal(hudWin.options.type, "panel");
  assert.ok(overlayWin.options.enableLargerThanScreen);
  assert.deepEqual({ ...overlayWin.bounds }, bounds);
  assert.equal(overlayWin.level, "screen-saver");
  windows.createSystemTray();
  assert.equal(tray.tip, "OpenSkydive");
  const item = (label) => tray.menu.find((entry) => entry.label === label);
  item("Hide the orb").click();
  assert.ok(!hudWin.visible && !item("Hide the orb"));
  item("Show the orb").click();
  assert.ok(hudWin.visible && item("Hide the orb"));
  item("Keep the orb on top").click();
  assert.equal(item("Keep the orb on top").checked, false);
  const share = "Show the orb, annotations and Settings on remote desktop";
  item(share).click();
  assert.ok(item(share).checked && !hudWin.protected && !overlayWin.protected);
  windows.openWelcomeWindow();
  assert.ok(windows.welcomeWin.protected && !item("Also show the setup guide").checked);
  hudWin.focus();
  assert.ok(await ipcMain["hud:yield-focus"]({ sender: hudWin.webContents }));
  assert.ok(hudWin.visible && !hudWin.focused && !windows.welcomeWin.visible);
  assert.equal(desktop(null, null).windows.hudWin.options.type, undefined);
});

test("macOS remembers the remote visibility switch, but not the setup guide", () => {
  const saved = {};
  const share = "Show the orb, annotations and Settings on remote desktop";
  const start = (options = {}) => {
    const { windows, tray, errors } = desktop(undefined, undefined, { platform: "darwin", spawned: true, saved, ...options });
    windows.createSystemTray();
    const { hudWin, overlayWin } = windows;
    const item = (label) => tray.menu.find((entry) => entry.label === label);
    return { windows, errors, item, shared: () => {
      const states = [!hudWin.protected, !overlayWin.protected, item(share).checked];
      assert.equal(new Set(states).size, 1, "The orb, the annotations and the menu disagree");
      return states[0];
    } };
  };

  const first = start();
  assert.equal(first.shared(), false);
  assert.equal(saved.text, undefined, "Starting saves nothing");
  first.item(share).click();
  first.item("Also show the setup guide").click();
  assert.ok(first.shared() && first.item("Also show the setup guide").checked);

  const second = start();
  assert.equal(second.shared(), true);
  assert.equal(second.item("Also show the setup guide").checked, false);
  second.windows.openWelcomeWindow();
  assert.ok(second.windows.welcomeWin.protected);

  // A daemon that this shell did not start cannot leave its windows out of the model's images.
  assert.equal(start({ spawned: false }).shared(), false);
  for (const name of ["HUD", "OVERLAY", "SETTINGS"]) {
    assert.equal(start({ env: { [`OPENSKYDIVE_${name}_ALLOW_CAPTURE`]: "0" } }).shared(), false, name);
  }

  second.item(share).click();
  assert.equal(second.shared(), false);
  assert.equal(start().shared(), false);
  for (const text of ["", "true", "1 1"]) {
    saved.text = text;
    assert.equal(start().shared(), false, text);
  }

  // Windows keeps its own default and saves nothing.
  saved.text = undefined;
  const windows = desktop(undefined, undefined, { spawned: true, saved });
  assert.equal(sharingMenu(windows).main.checked, true);
  sharingMenu(windows).main.click();
  assert.equal(sharingMenu(windows).main.checked, false);
  assert.equal(saved.text, undefined);
});

test("a visibility choice that cannot be saved still applies and says so", () => {
  const { windows, tray, errors } = desktop(undefined, undefined, { platform: "darwin", spawned: true, saved: { readOnly: true } });
  windows.createSystemTray();
  tray.menu.find((entry) => entry.label === "Show the orb, annotations and Settings on remote desktop").click();
  assert.ok(!windows.hudWin.protected && !windows.overlayWin.protected);
  assert.deepEqual(errors, ["Could not save this choice. It applies until you quit OpenSkydive."]);
});

test("the client reports its keyboard focus and a hand-off to the service", () => {
  const { client } = desktop();
  const sent = [];
  client.send = (message) => sent.push(message);
  client.setShellFocus(true);
  client.setShellFocus(false, true);
  assert.deepEqual(sent, [{ type: "shell_focus", focused: true }, { type: "shell_focus", focused: false, hand_off: true }]);
});

test("the orb and tray menus mirror the permission and hand a click back to the HUD", () => {
  const { windows, ipcMain, menus } = desktop();
  const sender = windows.hudWin.webContents;
  const sent = [];
  sender.send = (...args) => sent.push(args);
  const shown = () => {
    windows.buildTrayMenu();
    ipcMain.emit("hud:context-menu", { sender }, {});
    const [tray, orb] = menus.splice(0).map(menu => menu.find(item => item.label === "Permissions"));
    const plain = JSON.stringify(tray);
    assert.equal(JSON.stringify(orb), plain);
    return tray;
  };
  assert.equal(shown().enabled, false);

  ipcMain.emit("hud:policy-menu", { sender }, policyMenu("strict", false));
  let item = shown();
  assert.equal(item.enabled, true);
  assert.deepEqual(Array.from(item.submenu, row => [row.label, row.type, row.checked, row.enabled]), [
    ["Just show me", "radio", false, true], ["Ask every step", "radio", true, true], ["Go ahead", "radio", false, true],
  ]);
  item.submenu[0].click();
  assert.deepEqual(sent.at(-1), ["hud:set-policy", "guide"]);

  // Another window can't rewrite the menus.
  ipcMain.emit("hud:policy-menu", { sender: {} }, policyMenu("off", false));
  assert.equal(shown().submenu[1].checked, true);

  ipcMain.emit("hud:policy-menu", { sender }, policyMenu("strict", true));
  item = shown();
  assert.equal(item.submenu[0].label, "Stop the task to change permissions");
  assert.ok(item.submenu.every(row => row.type === "separator" || row.enabled === false));

  ipcMain.emit("hud:policy-menu", { sender }, null);
  assert.equal(shown().enabled, false);
});

test("menus never offer an advanced permission or check the wrong row for it", () => {
  for (const id of ["permissive", "balanced"]) {
    assert.equal(isEverydayPolicy(id), false);
    const { items } = policyMenu(id, false);
    // Electron checks the first radio row when none is checked, so the real choice needs a row.
    assert.deepEqual(items.filter(row => row.checked).map(row => [row.id, row.enabled]), [[id, false]]);
    assert.deepEqual(items.filter(row => row.enabled).map(row => row.id), ["guide", "strict", "off"]);
  }
  assert.equal(policyMenu("off", false).items.length, 3);
  // "Go ahead" is the unguarded direct-operation policy.
  assert.equal(isEverydayPolicy("off"), true);
  assert.deepEqual(policyMenu("off", false).items.filter(row => row.checked).map(row => row.id), ["off"]);
  assert.equal(policyMenu("off", false).items.find(row => row.id === "off").name, "Go ahead");
});

test("closing Settings asks about unsaved changes once, then always closes", () => {
  const { windows, ipcMain } = desktop();
  ipcMain.emit("settings:open");
  const win = windows.settingsWin;
  const sent = [];
  win.webContents.send = (name) => sent.push(name);
  const close = () => {
    let prevented = false;
    win.emit("close", { preventDefault: () => { prevented = true; } });
    assert.equal(prevented, true);
  };
  close();
  assert.deepEqual([win.isVisible(), sent], [false, []]);

  win.show();
  // Another window can't hold Settings open.
  ipcMain.emit("settings:unsaved", { sender: windows.hudWin.webContents }, true);
  close();
  assert.deepEqual([win.isVisible(), sent], [false, []]);

  for (const again of [close, () => ipcMain.emit("settings:close")]) {
    win.show();
    sent.length = 0;
    ipcMain.emit("settings:unsaved", { sender: win.webContents }, true);
    close();
    assert.deepEqual([win.isVisible(), sent], [true, ["settings:confirm-close"]]);
    again();
    assert.deepEqual([win.isVisible(), sent.length], [false, 1]);
  }

  win.show();
  sent.length = 0;
  ipcMain.emit("settings:unsaved", { sender: win.webContents }, true);
  ipcMain.emit("settings:unsaved", { sender: win.webContents }, false);
  close();
  assert.deepEqual([win.isVisible(), sent], [false, []]);
});

test("missing helper or a mismatched handoff cannot block submission", async () => {
  for (const current of [null, {}, { hwnd: 21, pid: 67 }, { hwnd: 22, pid: 66 }, { hwnd: 21, pid: 77 },
                         { hwnd: 21, pid: "66" }, new Error("missing helper")]) {
    let calls = 0;
    const { windows, ipcMain } = desktop(null, null, { focus: () => {
      if (++calls === 1) return { hwnd: 88, pid: 14 };
      if (current instanceof Error) throw current;
      return current;
    } });
    const sender = windows.hudWin.webContents;
    windows.showAndFocusInput();
    windows.hudWin.focus();
    const transfer = ipcMain["hud:yield-focus"];
    assert.equal(await transfer({ sender: {} }), false);
    const first = transfer({ sender });
    assert.equal(await transfer({ sender }), false);
    assert.equal(await first, true);
    assert.equal(windows.hudWin.isFocused(), false);
    assert.equal(await transfer({ sender }, true), true);
  }
})

test("a failed handoff still allows submission and clears the recorded target", async () => {
  let calls = 0;
  const { windows, ipcMain } = desktop(null, null, { focus: () => ++calls === 1 ? { hwnd: 30, pid: 82 } : null });
  const sender = windows.hudWin.webContents;
  windows.showAndFocusInput();
  windows.hudWin.focus();
  assert.ok(await ipcMain["hud:yield-focus"]({ sender }));
  assert.equal(windows.hudWin.isFocused(), false);
  assert.equal(await ipcMain["hud:yield-focus"]({ sender }, true), true);
  assert.equal(calls, 2);
})

test("packaged windows ignore an inherited Vite URL and serve the built UI", () => {
  const env = { VITE_DEV_SERVER_URL: "http://127.0.0.1:5173" };
  assert.equal(desktop(undefined, undefined, { env, packaged: true }).windows.VITE_DEV_URL, "");
  assert.equal(desktop(undefined, undefined, { env }).windows.VITE_DEV_URL, env.VITE_DEV_SERVER_URL);
});

test("Windows packages use the embedded interpreter and never fall through to PATH", () => {
  const bundled = join("App Files", "python", "python.exe");
  const python = (options) => desktop(undefined, undefined, options).windows.resolvePythonExecutable();
  assert.equal(python({ packaged: true, files: [bundled] }), bundled);
  assert.throws(() => python({ packaged: true }), /Bundled Python is missing/);
  assert.equal(python({ packaged: true, env: { OPENSKYDIVE_PYTHON: "custom.exe" }, files: ["custom.exe"] }), "custom.exe");
  assert.equal(python({ files: [bundled] }), "python");
});

const localFile = [
  "OPENSKYDIVE_HUD_ALLOW_CAPTURE=1", "OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE=1",
  "OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE=1", "OPENSKYDIVE_DAEMON_PORT=17891",
  "OPENSKYDIVE_HOME=./example", "OPENSKYDIVE_PYTHON=./env/python",
  "OPENSKYDIVE_GATEWAY_URL=ws://example.invalid", "OPENSKYDIVE_VISION_ONLY=1",
  "OPENSKYDIVE_GATEWAY_TOKEN=unused", "NODE_OPTIONS=ignored", "OPENSKYDIVE_HOLO_4BIT=1",
].join("\n");

test("ordinary startup uses only local launch preferences and opens the regular HUD", () => {
  const { windows, ipcMain, env } = desktop(undefined, undefined, { env: { npm_lifecycle_event: "start" }, localFile });
  assert.equal(windows.hudWin.protected, false);
  assert.equal(windows.overlayWin.protected, false);
  assert.equal(windows.settingsWin, null);
  ipcMain.emit("settings:open");
  assert.equal(windows.settingsWin.protected, false);
  const config = ipcMain["skydive:config"]();
  assert.ok(config.shareHud && config.shareSettings);
  assert.equal(config.daemonHttp, "http://127.0.0.1:17891");
  assert.equal(env.OPENSKYDIVE_HOME, join(desktopDir, "example"));
  assert.equal(env.OPENSKYDIVE_PYTHON, join(desktopDir, "env", "python"));
  assert.equal(env.OPENSKYDIVE_HOLO_4BIT, "1");
  for (const key of ["OPENSKYDIVE_VISION_ONLY", "OPENSKYDIVE_GATEWAY_URL", "OPENSKYDIVE_GATEWAY_TOKEN", "NODE_OPTIONS"]) {
    assert.equal(env[key], undefined);
  }
});

test("missing local preferences, explicit protection and other launch modes stay isolated", () => {
  const plain = { npm_lifecycle_event: "start" };
  const noFile = desktop(undefined, undefined, { env: plain });
  assert.ok(noFile.windows.hudWin.protected && noFile.windows.overlayWin.protected);
  const explicit = desktop("0", undefined, {
    env: { ...plain, OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE: "0", OPENSKYDIVE_HOLO_4BIT: "0" }, localFile,
  });
  assert.equal(explicit.env.OPENSKYDIVE_HOLO_4BIT, "0");
  explicit.ipcMain.emit("settings:open");
  assert.ok(explicit.windows.hudWin.protected && explicit.windows.overlayWin.protected && explicit.windows.settingsWin.protected);
  for (const env of [{ npm_lifecycle_event: "start:vision" }, { ...plain, OPENSKYDIVE_MODE: "virtual" },
    { ...plain, OPENSKYDIVE_MODE: "demo" }, { ...plain, OPENSKYDIVE_HOME: "another-profile" }]) {
    const other = desktop(undefined, undefined, { env, localFile });
    assert.equal(other.ipcMain["skydive:config"]().shareSettings, false);
    assert.equal(other.env.OPENSKYDIVE_DAEMON_PORT, undefined);
    assert.equal(other.env.OPENSKYDIVE_PYTHON, undefined);
    assert.equal(other.env.OPENSKYDIVE_HOLO_4BIT, undefined);
  }
});

function sharingMenu({ windows, menus }) {
  windows.buildTrayMenu();
  const template = menus.pop();
  return {
    main: template.find(item => item.label === "Show the orb, annotations and Settings on remote desktop"),
    setup: template.find(item => item.label === "Also show the setup guide"),
    language: template.find(item => item.label === "Interface language"),
  };
}

test("Windows desktop shares its own shell by default only with the child daemon", () => {
  for (const spawned of [true, false]) {
    const session = desktop(undefined, undefined, { spawned });
    const { windows, ipcMain } = session;
    assert.equal(sharingMenu(session).main.checked, spawned);
    assert.equal(windows.settingsWin, null);
    ipcMain.emit("settings:open");
    windows.openWelcomeWindow();
    assert.ok(windows.welcomeWin.protected);
    for (const win of [windows.hudWin, windows.overlayWin, windows.settingsWin]) {
      assert.equal(win.protected, !spawned);
      let prevented = false;
      win.emit("page-title-updated", { preventDefault() { prevented = true; } }, "Other title");
      assert.equal(prevented, true);
    }
    assert.equal(ipcMain["skydive:config"]().shareSettings, spawned);
    sharingMenu(session).main.click();
    assert.equal(sharingMenu(session).main.checked, !spawned);
    assert.equal(windows.settingsWin.protected, spawned);
  }
});

test("remote npm launches share the full Windows shell only with its own daemon", () => {
  const { scripts } = JSON.parse(readFileSync(join(desktopDir, "package.json"), "utf8"));
  for (const name of ["start:remote", "start:remote:vision"]) {
    assert.doesNotMatch(scripts[name], /_ALLOW_CAPTURE=/);
    assert.equal(scripts[name].includes("OPENSKYDIVE_VISION_ONLY=1"), name.endsWith(":vision"));
    const env = { npm_lifecycle_event: name };
    for (const spawned of [true, false]) {
      const session = desktop(undefined, undefined, { spawned, env });
      assert.equal(session.windows.settingsWin, null);
      session.ipcMain.emit("settings:open");
      session.windows.openWelcomeWindow();
      const { hudWin, overlayWin, settingsWin, welcomeWin } = session.windows;
      assert.equal(hudWin.protected, false);
      assert.equal(overlayWin.protected, !spawned);
      assert.equal(settingsWin.protected, !spawned);
      assert.ok(welcomeWin.protected);
      assert.equal(sharingMenu(session).main.checked, spawned);
    }
    const blocked = desktop("0", undefined, { spawned: true, env });
    blocked.ipcMain.emit("settings:open");
    const { hudWin, settingsWin, overlayWin } = blocked.windows;
    assert.ok(hudWin.protected && overlayWin.protected && settingsWin.protected);
  }
});

test("an explicit subset or a private local preference overrides the Windows default", () => {
  const privateSession = desktop(undefined, undefined, {
    spawned: true, env: { npm_lifecycle_event: "start" }, localFile: "OPENSKYDIVE_HUD_ALLOW_CAPTURE=0",
  });
  privateSession.ipcMain.emit("settings:open");
  const { hudWin, overlayWin, settingsWin } = privateSession.windows;
  assert.ok(hudWin.protected && overlayWin.protected && settingsWin.protected);
  assert.equal(sharingMenu(privateSession).main.checked, false);
  const subset = desktop("1", undefined, { spawned: true });
  subset.ipcMain.emit("settings:open");
  assert.equal(subset.windows.hudWin.protected, false);
  assert.ok(subset.windows.settingsWin.protected && subset.windows.overlayWin.protected);
  for (const mode of ["browser", "demo", "virtual"]) {
    const { ipcMain } = desktop(undefined, undefined, { spawned: true, env: { OPENSKYDIVE_MODE: mode } });
    assert.equal(ipcMain["skydive:config"]().shareSettings, false);
  }
});

test("one tray switch updates the orb, marks and open Settings and preserves the draft", () => {
  const session = desktop();
  const { windows, ipcMain, env } = session;
  const hud = [], settings = [];
  const read = () => ipcMain["skydive:config"]();
  const menu = () => sharingMenu(session);
  ipcMain.emit("settings:open");
  windows.openWelcomeWindow();
  const draft = windows.settingsWin;
  windows.hudWin.webContents.send = (...args) => hud.push(args);
  draft.webContents.send = (...args) => settings.push(args);
  ipcMain.emit("settings:unsaved", { sender: draft.webContents }, true);
  assert.ok(menu().language.submenu.some(item => item.label === "English"));
  assert.equal(menu().main.type, "checkbox");
  assert.equal(menu().main.checked, false);
  assert.equal(menu().setup, undefined);
  for (const visible of [true, false, true]) {
    menu().main.click();
    assert.equal(menu().main.checked, visible);
    assert.equal(read().shareHud, visible);
    assert.equal(read().shareSettings, visible);
    assert.deepEqual(hud.at(-1), ["skydive:sharing", visible]);
    assert.deepEqual(settings.at(-1), ["skydive:sharing", visible]);
    assert.equal(windows.settingsWin, draft);
    assert.ok(draft.visible);
    for (const win of [windows.hudWin, windows.overlayWin, draft]) {
      assert.equal(win.protected, !visible);
    }
    assert.ok(windows.welcomeWin.protected);
    if (visible) {
      assert.equal(menu().setup.checked, false);
      menu().setup.click();
      assert.ok(!windows.welcomeWin.protected && !draft.protected);
    }
  }
  assert.equal(env.OPENSKYDIVE_HUD_ALLOW_CAPTURE, undefined);
  assert.equal(env.OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE, undefined);
  ipcMain.emit("settings:close");
  assert.deepEqual(settings.at(-1), ["settings:confirm-close"]);
});

test("Settings opened later follows the tray and still hides before task submission", async () => {
  const session = desktop("1", "0", { env: { OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE: "1" } });
  const { ipcMain, windows } = session;
  assert.equal(sharingMenu(session).main.checked, false);
  sharingMenu(session).main.click();
  assert.equal(windows.settingsWin, null);
  ipcMain.emit("settings:open");
  const draft = windows.settingsWin;
  assert.ok(draft.visible && !draft.protected);
  assert.ok(await ipcMain["hud:yield-focus"]({ sender: windows.hudWin.webContents }));
  assert.equal(draft.visible, false);
  sharingMenu(session).main.click();
  assert.ok(draft.protected && !draft.visible);
  ipcMain.emit("settings:open");
  assert.ok(draft.visible && draft.protected);
});

test("the tray reflects launch switches and rolls back an incomplete change", () => {
  const session = desktop("1", "1", { env: { OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE: "1" } });
  assert.ok(sharingMenu(session).main.checked);
  session.windows.openWelcomeWindow();
  assert.ok(session.windows.welcomeWin.protected);
  sharingMenu(session).main.click();
  session.windows.overlayWin.setContentProtection = () => {};
  sharingMenu(session).main.click();
  assert.equal(session.errors.length, 1);
  assert.ok(!sharingMenu(session).main.checked);
  assert.ok(session.windows.hudWin.protected && session.windows.overlayWin.protected);
  assert.ok(session.windows.settingsWin.protected && session.windows.welcomeWin.protected);
  for (const mode of ["demo", "virtual", "browser"]) {
    assert.equal(sharingMenu(desktop(null, null, { env: { OPENSKYDIVE_MODE: mode } })).main, undefined);
  }
});

test("startup retains the explicit launch flags and hides the settings draft on handoff", async () => {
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

test("only the idle overlay can capture the mouse or forward a drawing edit to the HUD", () => {
  const { event, client, ipcMain, windows: { overlayWin, hudWin } } = desktop("1", "1");
  const panel = { sender: overlayWin.webContents }, other = { sender: hudWin.webContents };
  const ignored = [], sent = [];
  overlayWin.setIgnoreMouseEvents = (value, options) => ignored.push([value, options.forward]);
  client.send = payload => { sent.push(payload); return true; };
  hudWin.webContents.send = (name, edit) => {
    assert.equal(name, "hud:edit-drawing");
    assert.ok(client.editDrawing(edit));
  };
  const group_id = "local group";
  const move = { group_id, dx: 30, dy: -10 };
  const remove = { group_id, remove: true };
  event("state", { state: "idle" });
  event("overlay_snapshot", { snapshot: { screen: [1920, 1080], items: [{ kept: true, group_id }] } });
  ipcMain.emit("overlay:interactive", other, true);
  ipcMain.emit("overlay:edit", other, move);
  ipcMain.emit("overlay:edit", panel, { group_id, dx: 1.5, dy: 0 });
  assert.deepEqual(ignored, []);
  assert.deepEqual(sent, []);
  ipcMain.emit("overlay:interactive", panel, true);
  ipcMain.emit("overlay:edit", panel, { ...move, type: "task", text: "ignored" });
  event("state", { state: "running" });
  ipcMain.emit("overlay:interactive", panel, true);
  ipcMain.emit("overlay:edit", panel, remove);
  assert.deepEqual(ignored, [[false, true], [true, true]]);
  assert.deepEqual(sent, [{ type: "edit_drawing", ...move }]);
  event("state", { state: "idle" });
  ipcMain.emit("overlay:edit", panel, remove);
  assert.deepEqual(sent[1], { type: "edit_drawing", ...remove });
  event("overlay_snapshot", { snapshot: { screen: [1920, 1080], items: [] } });
  assert.equal(client.editDrawing(remove), false);
  assert.equal(overlayWin.visible, false);
});

test("answer cards survive a drawing clear and hide during tasks independently of hints", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: Date.now() });
  const { event, ipcMain, windows: { overlayWin } } = desktop("1", "1");
  const panel = { sender: overlayWin.webContents };
  event("state", { state: "running" });
  event("done", { answer: true, text: "Hello", verification: "unknown" });
  assert.ok(!overlayWin.visible);
  event("state", { state: "idle", status: "done" });
  assert.ok(overlayWin.visible);
  ipcMain.emit("overlay:answers", panel, true);
  event("annotation_clear", {});
  t.mock.timers.tick(120_000);
  assert.ok(overlayWin.visible);
  event("state", { state: "running", session_id: "next", task: "mark" });
  assert.ok(!overlayWin.visible);
  event("annotation", { annotation: { ttl_ms: 1000 }, expires_at: Date.now() / 1000 + 1 });
  event("state", { state: "idle", status: "done" });
  t.mock.timers.tick(2000);
  assert.ok(overlayWin.visible);
  ipcMain.emit("overlay:answers", panel, false);
  assert.ok(!overlayWin.visible);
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
  assert.match(timeline.at(-1).text, /configuration file/);
  event("error", { code: "protected_screen", reason: "client_window" });
  assert.match(timeline.at(-1).text, /target window/);
  event("error", { code: "protected_screen", reason: "protected_title" });
  assert.match(timeline.at(-1).text, /protected/);
});

test("hud:dodge-point moves the floating orb away only when it covers the target point", () => {
  const { event, windows: { hudWin } } = desktop("1", "1");
  hudWin.bounds = { x: 1800, y: 940, width: 72, height: 72 };
  hudWin.getBounds = () => ({ ...hudWin.bounds });
  const positions = [];
  hudWin.setPosition = (x, y) => {
    positions.push([x, y]);
    hudWin.bounds = { ...hudWin.bounds, x, y };
  };
  event("hud_dodge", { x: 100, y: 100 });
  assert.deepEqual(positions, []);
  event("hud_dodge", { x: 1830, y: 970 });
  assert.deepEqual(positions, [[16, 940]]);
});

test("repeated drawing updates do not resize or reactivate unchanged windows", () => {
  const { event, ipcMain, windows: { hudWin, overlayWin } } = desktop("1", "1");
  const changes = [];
  for (const win of [hudWin, overlayWin]) {
    win.getBounds = () => ({ ...win.bounds });
    win.setResizable = value => changes.push(value);
  }
  const layout = { expanded: false, width: 288, height: 92 };
  ipcMain.emit("hud:set-layout", {}, layout);
  assert.deepEqual(changes, [true, false]);
  for (let i = 0; i < 8; i++) {
    ipcMain.emit("hud:set-layout", {}, layout);
    event("annotation", { annotation: { ttl_ms: 1000 } });
  }
  assert.deepEqual(changes, [true, false]);
  assert.equal(overlayWin.visible, true);
  ipcMain.emit("hud:set-layout", {}, { ...layout, width: 420 });
  assert.deepEqual(changes, [true, false, true, false]);
  event("annotation_clear", {});
  assert.equal(overlayWin.visible, false);
});

test("a wide HUD can move vertically on a narrow remote display at 200% scaling", () => {
  const { event, screen, windows: { hudWin } } = desktop("1", "1");
  const area = { x: 0, y: 0, width: 800, height: 600 };
  screen.getDisplayNearestPoint = () => ({ bounds: area, workArea: area });
  screen.screenToDipPoint = ({ x, y }) => ({ x: x / 2, y: y / 2 });
  hudWin.bounds = { x: 190, y: 194, width: 420, height: 212 };
  hudWin.getBounds = () => ({ ...hudWin.bounds });
  const positions = [];
  hudWin.setPosition = (x, y) => positions.push([x, y]);
  event("hud_dodge", { x: 800, y: 600 });
  assert.deepEqual(positions, [[190, 16]]);

  // If neither axis clears the target, leave the controls where the user
  // placed them. The next observation will still have a privacy mask.
  hudWin.bounds = { x: 190, y: 50, width: 420, height: 500 };
  event("hud_dodge", { x: 800, y: 600 });
  assert.equal(positions.length, 1);
});
