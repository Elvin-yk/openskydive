// Run with node --experimental-strip-types desktop/tests/first-run.test.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import vm from "node:vm";

const main = readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
const require = createRequire(import.meta.url);
const noop = () => {};

// Load the real main process with a fake shell. Nothing starts and no permission is requested.
function shell({ platform = "darwin", packaged = true, argv = ["app"], env = {}, files = [], grants = {},
                 languages = [] } = {}) {
  const saved = {};
  const calls = [];
  const ipcMain = new EventEmitter();
  ipcMain.handle = (name, handler) => { ipcMain[name] = handler; };
  class Window extends EventEmitter {
    webContents = Object.assign(new EventEmitter(), {
      send: noop,
      setWindowOpenHandler: noop,
      reload: () => calls.push(["reload", this.url]),
    });
    visible = false;
    protected = false;
    constructor(options) { super(); this.options = options; }
    removeMenu = noop;
    hookWindowMessage = noop;
    setVisibleOnAllWorkspaces = noop;
    setAlwaysOnTop = noop;
    isAlwaysOnTop = () => true;
    setTitle = title => { this.title = title; };
    isDestroyed = () => false;
    isVisible = () => this.visible;
    isFocused = () => false;
    show = () => { this.visible = true; };
    showInactive = this.show;
    focus = noop;
    hide = () => { this.visible = false; };
    close = () => { this.visible = false; this.emit("closed"); };
    setContentProtection = value => { this.protected = value; };
    loadURL = url => { this.url = url; this.emit("ready-to-show"); };
  }
  const electron = {
    app: {
      isPackaged: packaged, requestSingleInstanceLock: () => false, getPath: () => "user-data",
      getPreferredSystemLanguages: () => languages,
      quit: () => calls.push(["quit"]), relaunch: options => calls.push(["relaunch", [...options.args]]),
    },
    BrowserWindow: Window, ipcMain, Menu: { buildFromTemplate: items => items }, nativeImage: { createFromBuffer: noop }, nativeTheme: {},
    desktopCapturer: { getSources: async options => { calls.push(["sources", options.thumbnailSize.width]); return []; } },
    shell: { openExternal: async url => { calls.push(["open", url]); } },
    systemPreferences: {
      getMediaAccessStatus: kind => grants[kind] ?? "not-determined",
      isTrustedAccessibilityClient: prompt => { if (prompt) calls.push(["accessibility"]); return grants.accessibility === true; },
      askForMediaAccess: async kind => { calls.push(["ask", kind]); },
    },
    screen: { getPrimaryDisplay: () => ({ bounds: { x: 0, y: 0, width: 1440, height: 900 },
      workArea: { x: 0, y: 25, width: 1440, height: 800 } }) },
  };
  const process = { platform, pid: 7, argv, env, resourcesPath: "Resources" };
  const api = vm.runInNewContext(main + `
    uiBaseUrl = "http://localhost";
    loadLanguage();
    setupIpc();
    ({ RUN_MODE, needsWelcome, openWelcomeWindow, openSettingsWindow, loadLanguage, restartApp, resolvePythonExecutable, createHudWindow, buildTrayMenu,
       get hudWin() { return hudWin; }, get welcomeWin() { return welcomeWin; },
       get settingsWin() { return settingsWin; } });
  `, {
    process, Buffer, __dirname: fileURLToPath(new URL("../electron", import.meta.url)), setTimeout, clearTimeout, console,
    require: name => name === "electron" ? electron : name === "node:fs" ? {
      ...require(name), existsSync: file => files.includes(file),
      writeFileSync: (file, text) => { saved[file] = text; calls.push(["write", file]); },
      readFileSync: (file, encoding) => saved[file] ?? readFileSync(file, encoding),
    } : name === "node:os" ? { homedir: () => "home" } : require(name),
  });
  calls.length = 0; // The refused instance lock already asked this fake app to quit.
  return { api, calls, ipcMain, process };
}

test("only a new profile in ordinary desktop mode opens the guide", () => {
  const first = options => shell(options).api.needsWelcome();
  assert.equal(first(), true);
  assert.equal(first({ files: [join("home", ".openskydive", "config.json")] }), false);
  assert.equal(first({ files: [join("user-data", "welcome-complete")] }), false);
  assert.equal(first({ env: { OPENSKYDIVE_HOME: "profile" }, files: [join("profile", "config.json")] }), false);
  assert.equal(first({ env: { OPENSKYDIVE_GATEWAY_URL: "ws://localhost:8780" } }), false);
  assert.equal(first({ env: { OPENSKYDIVE_MODE: "virtual" } }), false);
  assert.equal(first({ argv: ["app", "--demo"] }), false);
});

test("the guide protects credentials and requests access only from its own window", async () => {
  const { api, calls, ipcMain } = shell({ grants: { screen: "granted" } });
  api.openWelcomeWindow("model");
  const page = api.welcomeWin;
  assert.equal(page.url, "http://localhost/welcome.html#model");
  assert.ok(page.visible && page.protected);
  assert.deepEqual({ ...ipcMain["welcome:access"]().permissions },
    { screen: "granted", accessibility: "missing", microphone: "missing" });
  const request = (sender, kind) => ipcMain["welcome:request-access"]({ sender }, kind);
  await request({}, "screen");
  await request(page.webContents, "camera");
  assert.deepEqual(calls, []);
  await request(page.webContents, "screen");
  assert.deepEqual(calls.splice(0), [["sources", 0],
    ["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"]]);
  await request(page.webContents, "microphone");
  assert.deepEqual(calls.splice(0), [["ask", "microphone"]]);
  ipcMain.emit("welcome:finish", { sender: {} }, false);
  assert.ok(api.welcomeWin && !calls.length);
  ipcMain.emit("welcome:finish", { sender: page.webContents }, false);
  assert.equal(api.welcomeWin, null);
  assert.deepEqual(calls, [["write", join("user-data", "welcome-complete")]]);
});

test("other systems report no per-application permissions", async () => {
  const { api, calls, ipcMain } = shell({ platform: "win32" });
  api.openWelcomeWindow();
  assert.equal(ipcMain["welcome:access"]().permissions, null);
  await ipcMain["welcome:request-access"]({ sender: api.welcomeWin.webContents }, "screen");
  assert.deepEqual(calls, []);
});

test("submitting a task hides an open guide before the first observation", async () => {
  const { api, ipcMain } = shell();
  api.createHudWindow("http://localhost");
  api.openWelcomeWindow();
  const page = api.welcomeWin;
  await ipcMain["hud:yield-focus"]({ sender: {} });
  assert.equal(page.visible, true);
  assert.equal(await ipcMain["hud:yield-focus"]({ sender: api.hudWin.webContents }), true);
  assert.equal(page.visible, false);
});

test("the interface follows the system language until Settings names one", async () => {
  const title = options => { const { api } = shell(options); api.openWelcomeWindow(); return api.welcomeWin.options.title; };
  assert.equal(title(), "Welcome to OpenSkydive");
  assert.equal(title({ languages: ["fr-FR", "de"] }), "Welcome to OpenSkydive");
  assert.equal(title({ languages: ["en-GB", "zh-Hans-CN"] }), "Welcome to OpenSkydive");
  assert.equal(title({ languages: ["fr-FR", "zh-Hans-CN"] }), "欢迎使用 OpenSkydive");

  const { api, calls, ipcMain } = shell({ languages: ["zh-Hans-CN"] });
  const current = () => { const event = {}; ipcMain.emit("skydive:language", event); return { ...event.returnValue }; };
  const choose = (sender, value) => ipcMain["settings:language"]({ sender }, value);
  assert.deepEqual(current(), { language: "zh-CN", choice: "" });
  api.createHudWindow("http://localhost");
  api.openSettingsWindow();
  api.openWelcomeWindow("model");
  const settingsPage = api.settingsWin.webContents;
  const welcomePage = api.welcomeWin.webContents;
  const hudPage = api.hudWin.webContents;
  assert.equal(await choose({}, "en"), false);
  assert.equal(await choose(settingsPage, "../config"), false);
  assert.deepEqual(calls, []);
  // Switching to a different language live-reloads open idle windows and returns false (no restart needed).
  assert.equal(await choose(settingsPage, "en"), false);
  assert.deepEqual(current(), { language: "en", choice: "en" });
  assert.equal(api.settingsWin.title, "OpenSkydive Settings");
  assert.equal(api.welcomeWin.title, "Welcome to OpenSkydive");
  assert.deepEqual(calls, [
    ["write", join("user-data", "language")],
    ["reload", "http://localhost/hud.html"],
    ["reload", "http://localhost/settings.html"],
    ["reload", "http://localhost/welcome.html#model"],
  ]);
  calls.length = 0;
  // Choosing the same effective language skips reloading.
  assert.equal(await choose(welcomePage, "en"), false);
  assert.deepEqual(calls, [["write", join("user-data", "language")]]);
  calls.length = 0;
  // While a task is running (policyMenu.locked), defer HUD reload and return true.
  ipcMain.emit("hud:policy-menu", { sender: hudPage }, { locked: true, items: [] });
  assert.equal(await choose(welcomePage, ""), true);
  assert.deepEqual(current(), { language: "zh-CN", choice: "" });
  assert.equal(api.settingsWin.title, "OpenSkydive 设置");
  assert.deepEqual(calls, [
    ["write", join("user-data", "language")],
    ["reload", "http://localhost/settings.html"],
    ["reload", "http://localhost/welcome.html#model"],
  ]);
  calls.length = 0;
  // Tray menu exposes Interface language radio items that update and reload idle windows.
  const menu = api.buildTrayMenu();
  const langItem = menu.find(item => item.label === "界面语言");
  assert.ok(langItem && Array.isArray(langItem.submenu));
  assert.deepEqual(Array.from(langItem.submenu, item => [item.label, item.type, item.checked]), [
    ["跟随系统", "radio", true],
    ["English", "radio", false],
    ["简体中文", "radio", false],
  ]);
  ipcMain.emit("hud:policy-menu", { sender: hudPage }, { locked: false, items: [] });
  langItem.submenu[1].click();
  assert.deepEqual(current(), { language: "en", choice: "en" });
  assert.deepEqual(calls, [
    ["write", join("user-data", "language")],
    ["reload", "http://localhost/hud.html"],
    ["reload", "http://localhost/settings.html"],
    ["reload", "http://localhost/welcome.html#model"],
  ]);
  calls.length = 0;
  // Unsaved Settings edits defer reloading settingsWin and return true.
  ipcMain.emit("settings:unsaved", { sender: settingsPage }, true);
  assert.equal(await choose(settingsPage, "zh-CN"), true);
  assert.deepEqual(current(), { language: "zh-CN", choice: "zh-CN" });
  assert.deepEqual(calls, [
    ["write", join("user-data", "language")],
    ["reload", "http://localhost/hud.html"],
    ["reload", "http://localhost/welcome.html#model"],
  ]);
  calls.length = 0;
  // settings:relaunch is accepted from Welcome and Settings, and ignored from untrusted senders.
  ipcMain.emit("settings:relaunch", { sender: {} });
  assert.deepEqual(calls, []);
  ipcMain.emit("settings:relaunch", { sender: welcomePage });
  assert.equal(calls[0][0], "relaunch");
  assert.equal(calls[1][0], "quit");
  calls.length = 0;
  ipcMain.emit("settings:relaunch", { sender: settingsPage });
  assert.equal(calls[0][0], "relaunch");
  assert.equal(calls[1][0], "quit");
});

test("the demo flag selects the virtual desktop and can be left again", async () => {
  const start = shell({ argv: ["app", "--profile"] });
  assert.equal(start.api.RUN_MODE, "real");
  await start.api.restartApp(true);
  assert.deepEqual(start.calls, [["relaunch", ["--profile", "--demo"]], ["quit"]]);

  const demo = shell({ argv: ["app", "--demo"], env: { OPENSKYDIVE_MODE: "demo" } });
  assert.equal(demo.api.RUN_MODE, "demo");
  await demo.api.restartApp(false);
  assert.deepEqual(demo.calls, [["relaunch", []], ["quit"]]);
  assert.equal(demo.process.env.OPENSKYDIVE_MODE, undefined);
});

test("the packaged Mac app uses only its bundled interpreter", () => {
  const bundled = join("Resources", "python", "bin", "python3");
  assert.equal(shell({ files: [bundled] }).api.resolvePythonExecutable(), bundled);
  assert.throws(() => shell().api.resolvePythonExecutable(), /Install OpenSkydive again/);
});
