"use strict";

const path = require("node:path");
const os = require("node:os");
const fs = require("node:fs");
const crypto = require("node:crypto");
const http = require("node:http");
const zlib = require("node:zlib");
const { spawn, execFile, execFileSync } = require("node:child_process");
const {
  app,
  BrowserWindow,
  desktopCapturer,
  dialog,
  Menu,
  Tray,
  globalShortcut,
  ipcMain,
  nativeImage,
  nativeTheme,
  screen,
  session,
  shell,
  systemPreferences,
} = require("electron");

const CAPTURE_FLAGS = ["OPENSKYDIVE_HUD_ALLOW_CAPTURE", "OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE",
  "OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE"];

// A named launcher or an explicitly selected profile owns its environment.
// Keep provider routes, credentials and input permissions out of this file.
function loadLocalDesktopPreferences() {
  const env = process.env;
  if (env.npm_lifecycle_event !== "start" || env.OPENSKYDIVE_HOME ||
      (env.OPENSKYDIVE_MODE && env.OPENSKYDIVE_MODE !== "real")) return;
  const dir = path.resolve(__dirname, "..");
  let local;
  try {
    local = require("node:util").parseEnv(fs.readFileSync(path.join(dir, ".env.local"), "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") return;
    throw error;
  }
  for (const key of ["OPENSKYDIVE_HOME", "OPENSKYDIVE_PYTHON"]) {
    if (local[key] && env[key] === undefined) env[key] = path.resolve(dir, local[key]);
  }
  const port = local.OPENSKYDIVE_DAEMON_PORT;
  if (port && env.OPENSKYDIVE_DAEMON_PORT === undefined) {
    if (!/^[1-9]\d{0,4}$/.test(port) || Number(port) > 65535) throw new Error("Invalid local daemon port");
    env.OPENSKYDIVE_DAEMON_PORT = port;
  }
  for (const key of CAPTURE_FLAGS) {
    if (env[key] === undefined && ["0", "1"].includes(local[key])) env[key] = local[key];
  }
  if (env.OPENSKYDIVE_HOLO_4BIT === undefined && local.OPENSKYDIVE_HOLO_4BIT === "1") {
    env.OPENSKYDIVE_HOLO_4BIT = "1";
  }
}

const OPEN_SETTINGS_ON_START = process.env.OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE === "1";
loadLocalDesktopPreferences();

const DAEMON_HOST = process.env.OPENSKYDIVE_DAEMON_HOST || "127.0.0.1";
const DAEMON_PORT = Number(process.env.OPENSKYDIVE_DAEMON_PORT || 9998);
const DAEMON_HTTP = `http://${DAEMON_HOST}:${DAEMON_PORT}`;
const DAEMON_WS = `ws://${DAEMON_HOST}:${DAEMON_PORT}/ws`;
// Finder and Explorer launches have no environment. The flag selects the scripted virtual desktop.
const RUN_MODE = process.argv?.includes("--demo") ? "demo" : (process.env.OPENSKYDIVE_MODE || "real").toLowerCase();
const VISION_ONLY = RUN_MODE !== "demo" && process.env.OPENSKYDIVE_VISION_ONLY === "1";
const GATEWAY_URL = RUN_MODE === "demo" ? "" : process.env.OPENSKYDIVE_GATEWAY_URL || "";
const GATEWAY_TOKEN = process.env.OPENSKYDIVE_GATEWAY_TOKEN || "";
const REALTIME_MODE = (process.env.OPENSKYDIVE_REALTIME || "0") === "1";
const EMBEDDED_PROVIDER = RUN_MODE === "demo" ? "mock" : process.env.OPENSKYDIVE_PROVIDER || "";
const AUTO_SPAWN = (process.env.OPENSKYDIVE_AUTO_SPAWN || "1") !== "0";
const VITE_DEV_URL = app.isPackaged ? "" : process.env.VITE_DEV_SERVER_URL || "";

const remoteLaunch = ["start:remote", "start:remote:vision"].includes(process.env.npm_lifecycle_event);
const hudFlag = process.env.OPENSKYDIVE_HUD_ALLOW_CAPTURE;
let shareHud = RUN_MODE === "real" && (hudFlag === "1" || (remoteLaunch && hudFlag === undefined));
let shareOverlay = process.env.OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE === "1";
let shareSettings = shareHud && process.env.OPENSKYDIVE_SETTINGS_ALLOW_CAPTURE === "1";
// The tray offers the setup guide separately where it has a switch.
const REMOTE_SWITCH = ["win32", "darwin"].includes(process.platform);
let shareSetup = !REMOTE_SWITCH && shareSettings;
const ORB_COLLAPSED_SIZE = 92;

let hudWin = null;
let settingsWin = null;
let welcomeWin = null;

// Pages send a service name. They can never choose the address that opens.
const KEY_PAGES = {
  openai: "https://platform.openai.com/api-keys",
  anthropic: "https://platform.claude.com/keys/api-keys",
  gemini: "https://aistudio.google.com/api-keys",
  openrouter: "https://openrouter.ai/settings/keys",
  deepseek: "https://platform.deepseek.com/api_keys",
  qwen: "https://bailian.console.aliyun.com/cn-beijing/model/settings/api-key",
  "qwen-intl": "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key",
  ollama: "https://ollama.com/download",
};
let overlayWin = null;
let overlayHideTimer = null;
// null until the renderer has an authoritative scene, Infinity while held.
let overlaySceneUntil = null;
let overlayHintUntil = 0;
let overlayHasAnswers = false;
let overlayIdle = false;
let overlayInteractive = false;
let tray = null;
let daemonProc = null;
let daemonToken = "";
let staticServer = null;
let uiBaseUrl = "";
let isQuitting = false;
let orbAnchor = null; // { right, bottom } in screen DIP coordinates
let keyboardTarget = null;
let keyboardApproval = null;
let approvalKeys = null;
let reviewTarget = null;
let focusPending = false;

// ------------------------------------------------------------------ Interface language
// English text in the code is the key. Every file in locales/ translates it.
const LOCALES = path.join(__dirname, "..", "locales");
const LANGUAGE_NAMES = { en: "English", "zh-CN": "简体中文" };
let language = "en";
let messages = {};

function languageFile() {
  return path.join(app.getPath("userData"), "language");
}

function languages() {
  return ["en", ...fs.readdirSync(LOCALES).filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -5))];
}

function languageChoice() {
  try {
    const saved = fs.readFileSync(languageFile(), "utf8").trim();
    return languages().includes(saved) ? saved : "";
  } catch {
    return "";
  }
}

// The first system language with a translation wins. Regional variants share one.
function loadLanguage() {
  const known = languages();
  const base = (tag) => tag.toLowerCase().split(/[-_]/)[0];
  language = languageChoice() || app.getPreferredSystemLanguages()
    .map((tag) => known.find((id) => base(id) === base(tag))).find(Boolean) || "en";
  messages = language === "en" ? {} : JSON.parse(fs.readFileSync(path.join(LOCALES, `${language}.json`), "utf8"));
}

function t(text) {
  return messages[text] ?? text;
}

// ------------------------------------------------------------------ PNG Icon Generator (zero deps)
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c ^= buf[i];
    for (let k = 0; k < 8; k += 1) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

function createOrbIcon(size = 32, scaleFactor = 1) {
  const raw = Buffer.alloc((size * 4 + 1) * size);
  const cx = (size - 1) / 2;
  const cy = (size - 1) / 2;
  const radius = size * 0.44;

  for (let y = 0; y < size; y += 1) {
    const rowStart = y * (size * 4 + 1);
    raw[rowStart] = 0; // filter: none
    for (let x = 0; x < size; x += 1) {
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const px = rowStart + 1 + x * 4;
      if (dist > radius + 1.0) {
        raw[px] = 0;
        raw[px + 1] = 0;
        raw[px + 2] = 0;
        raw[px + 3] = 0;
        continue;
      }
      const aa = Math.max(0, Math.min(1, radius + 0.6 - dist));
      // Sky, curved horizon and first light, matching desktop/src/shared/orb.css.
      const down = 0.5 + dy / (2 * radius);
      const across = dx / (2 * radius);
      const edge = (Math.hypot(across / 0.95, (down - 1.215) / 0.575) - 1) * 0.575; // Below zero is ground.
      const stop = (from, to, at) => from.map((c, i) => c + (to[i] - c) * Math.max(0, Math.min(1, at)));
      let color = down < 0.34 ? stop([23, 70, 209], [61, 147, 255], down / 0.34)
        : stop([61, 147, 255], [196, 234, 255], (down - 0.34) / 0.32);
      color = stop(color, [255, 180, 134], 0.9 * (1 - edge / 0.13));
      const ground = stop([61, 147, 255], [18, 52, 156], -edge / 0.3);
      color = stop(color, ground, 0.5 - edge * 2 * radius);
      // Subtle bright ring edge.
      if (dist > radius - 1.4 && dist <= radius + 0.2) color = stop(color, [255, 255, 255], 0.24);
      const [r, g, b] = color.map(Math.round);

      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
      raw[px + 3] = Math.round(255 * aa);
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const png = Buffer.concat([
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", zlib.deflateSync(raw)),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
  return nativeImage.createFromBuffer(png, { scaleFactor });
}

// ------------------------------------------------------------------ Static UI Server
function startDistStaticServer() {
  return new Promise((resolve, reject) => {
    if (VITE_DEV_URL) {
      uiBaseUrl = VITE_DEV_URL.replace(/\/$/, "");
      resolve(uiBaseUrl);
      return;
    }
    const { createUiServer } = require("./ui-server.cjs");
    staticServer = createUiServer(DAEMON_HTTP, DAEMON_WS);
    staticServer.on("error", reject);
    staticServer.listen(0, "127.0.0.1", () => {
      const addr = staticServer.address();
      uiBaseUrl = `http://127.0.0.1:${addr.port}`;
      resolve(uiBaseUrl);
    });
  });
}

// ------------------------------------------------------------------ Local Python Daemon
function resolvePythonExecutable() {
  if (process.env.OPENSKYDIVE_PYTHON && fs.existsSync(process.env.OPENSKYDIVE_PYTHON)) {
    return process.env.OPENSKYDIVE_PYTHON;
  }
  if (app.isPackaged && ["win32", "darwin"].includes(process.platform)) {
    const bundled = process.platform === "win32"
      ? path.join(process.resourcesPath, "python", "python.exe")
      : path.join(process.resourcesPath, "python", "bin", "python3");
    if (!fs.existsSync(bundled)) {
      throw new Error(process.platform === "win32"
        ? "Bundled Python is missing. Install OpenSkydive again."
        : "Bundled Python is missing. Install OpenSkydive again from the disk image.");
    }
    return bundled;
  }
  const repoRoot = path.resolve(__dirname, "..", "..");
  const candidates =
    process.platform === "win32"
      ? [path.join(repoRoot, ".venv", "Scripts", "python.exe"), "python"]
      : [path.join(repoRoot, ".venv", "bin", "python"), "python3", "python"];
  for (const c of candidates) {
    if (c === "python" || c === "python3" || fs.existsSync(c)) {
      return c;
    }
  }
  return "python";
}

function checkDaemonHealth() {
  return new Promise((resolve) => {
    const req = http.get(`${DAEMON_HTTP}/api/health`, { timeout: 1200 }, (res) => {
      let data = "";
      res.setEncoding("utf8");
      res.on("data", (s) => { if (data.length < 4096) data += s; });
      res.on("error", () => resolve(false));
      res.on("end", () => {
        try {
          const info = JSON.parse(data);
          if (res.statusCode !== 200 || info.ok !== true) return resolve(false);
          // Never attach a sandbox HUD to an existing real-desktop daemon.
          const expected = RUN_MODE === "demo" ? "virtual" : RUN_MODE;
          if (info.runtime !== expected || (VISION_ONLY && !info.vision_only)) {
            return resolve("incompatible");
          }
          resolve(true);
        } catch {
          resolve(false);
        }
      });
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensureDaemonRunning() {
  if (!["demo", "virtual", "real", "browser"].includes(RUN_MODE)) {
    throw new Error("Unknown OPENSKYDIVE_MODE. Choose demo, virtual, browser or real.");
  }
  const health = await checkDaemonHealth();
  if (health === "incompatible") throw new Error(t("OpenSkydive is already running in another mode. Quit the old client first, or set a different OPENSKYDIVE_DAEMON_PORT."));
  if (health === true) return;
  if (!AUTO_SPAWN) {
    throw new Error(t("Not connected to the specified local service. Check the run mode and port."));
  }
  if (RUN_MODE === "browser") {
    throw new Error(t("Start the local service with the --browser option first."));
  }
  const repoRoot = path.resolve(__dirname, "..", "..");
  const py = resolvePythonExecutable();
  const args = [
    "-m",
    "openskydive",
    "daemon",
    "--host",
    DAEMON_HOST,
    "--port",
    String(DAEMON_PORT),
  ];
  if (RUN_MODE === "demo") {
    args.push("--demo");
  } else if (RUN_MODE === "virtual") {
    args.push("--virtual");
  }
  if (VISION_ONLY) args.push("--vision-only");
  if (REALTIME_MODE) {
    args.push("--realtime");
  }
  if (GATEWAY_URL) {
    args.push("--gateway-url", GATEWAY_URL);
  } else if (RUN_MODE === "demo") {
    args.push("--embedded-gateway");
    if (EMBEDDED_PROVIDER) {
      args.push("--provider", EMBEDDED_PROVIDER);
    }
  } else if (EMBEDDED_PROVIDER) {
    args.push("--provider", EMBEDDED_PROVIDER);
  }

  daemonToken = crypto.randomBytes(32).toString("hex");
  const childEnv = {
    ...process.env,
    PYTHONUTF8: "1",
    OPENSKYDIVE_SHELL_PID: String(process.pid),
    OPENSKYDIVE_DAEMON_TOKEN: daemonToken,
    ...(uiBaseUrl ? { OPENSKYDIVE_ALLOWED_ORIGINS: uiBaseUrl } : {}),
  };
  if (app.isPackaged && process.platform === "darwin" && !process.env.OPENSKYDIVE_PYTHON) {
    // Keep the runtime isolated, and never write caches into the signed bundle.
    delete childEnv.PYTHONPATH;
    delete childEnv.PYTHONHOME;
    childEnv.PYTHONNOUSERSITE = childEnv.PYTHONDONTWRITEBYTECODE = "1";
  }
  if (RUN_MODE === "demo") {
    delete childEnv.OPENSKYDIVE_GATEWAY_URL;
    delete childEnv.OPENSKYDIVE_GATEWAY_TOKEN;
  } else if (GATEWAY_TOKEN) {
    childEnv.OPENSKYDIVE_GATEWAY_TOKEN = GATEWAY_TOKEN;
  }

  console.log(`[openskydive] starting local daemon: ${py} ${args.join(" ")}`);
  let exitedEarly = false;
  daemonProc = spawn(py, args, {
    cwd: repoRoot,
    stdio: ["ignore", "pipe", "pipe"],
    env: childEnv,
    windowsHide: true,
  });

  daemonProc.on("error", (err) => {
    exitedEarly = true;
    daemonProc = null;
    console.error(`[openskydive] failed to spawn local daemon (${py}): ${err.message}`);
  });
  daemonProc.stdout.on("data", (buf) => {
    process.stdout.write(`[daemon] ${buf}`);
  });
  daemonProc.stderr.on("data", (buf) => {
    process.stderr.write(`[daemon] ${buf}`);
  });
  daemonProc.on("exit", (code) => {
    exitedEarly = true;
    daemonProc = null;
    if (code !== null && code !== 0) {
      console.error(`[openskydive] daemon exited with code ${code}`);
    }
  });

  // The first launch after a download also waits for the system to scan the runtime.
  const attempts = app.isPackaged ? 200 : 75;
  for (let i = 0; i < attempts && !exitedEarly; i += 1) {
    if ((await checkDaemonHealth()) === true) return;
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(t("Couldn't start the local service. Check the Python environment, port and run mode."));
}

function remoteVisibilityFile() {
  return path.join(app.getPath("userData"), "remote-visibility");
}

function remoteVisibilitySaved() {
  try {
    return fs.readFileSync(remoteVisibilityFile(), "utf8").trim() === "1";
  } catch {
    return false;
  }
}

function configureCaptureVisibility() {
  // Only a daemon launched by this shell receives its PID for local filtering.
  // Preserve explicit launch choices, including sharing just the orb.
  if (RUN_MODE !== "real" || !daemonProc?.pid || CAPTURE_FLAGS.some(key => process.env[key] !== undefined)) return;
  // Windows starts visible. macOS starts private until the user turns the switch on.
  if (process.platform === "win32" || (process.platform === "darwin" && remoteVisibilitySaved())) {
    shareHud = shareOverlay = shareSettings = true;
  }
}

function hardenWebContents(win, allowedOrigin) {
  // Keep native roles stable across navigation and renderer reloads.
  win.on("page-title-updated", event => event.preventDefault());
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (ev, url) => {
    try {
      if (new URL(url).origin !== new URL(allowedOrigin).origin) {
        ev.preventDefault();
      }
    } catch (_) {
      ev.preventDefault();
    }
  });
}

function sameBounds(current, next) {
  return current && current.x === next.x && current.y === next.y &&
    current.width === next.width && current.height === next.height;
}

function setOverlayBounds(win, bounds) {
  if (sameBounds(win.getBounds?.(), bounds)) return;
  const canToggle = typeof win.setResizable === "function";
  if (canToggle) win.setResizable(true);
  win.setBounds(bounds, false);
  if (canToggle) win.setResizable(false);
}

// ------------------------------------------------------------------ Overlay Window
function createOverlayWindow(baseUrl) {
  if (RUN_MODE === "demo") {
    return;
  }
  const display = screen.getPrimaryDisplay();
  const { x, y, width, height } = display.bounds;

  overlayWin = new BrowserWindow({
    title: "OpenSkydive Overlay",
    x,
    y,
    width,
    height,
    transparent: true,
    frame: false,
    thickFrame: false,
    autoHideMenuBar: true,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    focusable: false,
    skipTaskbar: true,
    hasShadow: false,
    // Otherwise macOS moves the window below the menu bar and shortens it.
    enableLargerThanScreen: true,
    alwaysOnTop: true,
    show: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  overlayWin.removeMenu();
  hardenWebContents(overlayWin, baseUrl);
  overlayWin.setIgnoreMouseEvents(true, { forward: true });
  overlayWin.webContents.on("render-process-gone", () => {
    overlayHasAnswers = false;
    hideOverlayWindow();
  });
  overlayWin.on("unresponsive", () => setOverlayInteractive(false));
  // Electron forwards mouse moves through ignored windows on Windows and macOS only.
  if (process.platform === "linux") {
    let previous = null;
    const poll = setInterval(() => {
      if (!overlayIdle || !overlayWin.isVisible() || overlayInteractive ||
          (!overlayHasAnswers && overlaySceneUntil !== Infinity)) {
        previous = null;
        return;
      }
      const point = screen.getCursorScreenPoint();
      if (point.x === previous?.x && point.y === previous?.y) return;
      previous = point;
      const bounds = overlayWin.getBounds();
      overlayWin.webContents.send("overlay:event", { kind: "pointer", x: point.x - bounds.x, y: point.y - bounds.y });
    }, 32);
    overlayWin.on("closed", () => clearInterval(poll));
  }
  // Annotations are mapped to the full display, including the taskbar, the Dock and the menu bar.
  overlayWin.setAlwaysOnTop(true, REMOTE_SWITCH ? "screen-saver" : "floating");
  if (REMOTE_SWITCH) setOverlayBounds(overlayWin, display.bounds);
  overlayWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  if (!shareOverlay) {
    try {
      overlayWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  } else {
    console.log("[openskydive] Annotations are visible to screen capture.");
  }

  overlayWin.loadURL(`${baseUrl}/overlay.html`);
  overlayWin.on("closed", () => {
    overlayWin = null;
    overlaySceneUntil = null;
    overlayHintUntil = 0;
    overlayIdle = overlayInteractive = overlayHasAnswers = false;
    clearOverlayHideTimer();
  });
}

// ------------------------------------------------------------------ Overlay visibility helpers
function setOverlayInteractive(value) {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  const interactive = value === true && overlayIdle && overlayWin.isVisible();
  if (interactive === overlayInteractive) return;
  overlayInteractive = interactive;
  overlayWin.setIgnoreMouseEvents(!interactive, { forward: true });
}

function showOverlayWindow() {
  if (!overlayWin || overlayWin.isDestroyed()) return;
  if (!overlayWin.isVisible()) {
    overlayWin.showInactive();
    if (REMOTE_SWITCH) {
      setOverlayBounds(overlayWin, screen.getPrimaryDisplay().bounds);
    }
  }
}

function hideOverlayWindow() {
  setOverlayInteractive(false);
  if (overlayWin && !overlayWin.isDestroyed() && overlayWin.isVisible()) {
    overlayWin.hide();
  }
}

function clearOverlayHideTimer() {
  if (overlayHideTimer) {
    clearTimeout(overlayHideTimer);
    overlayHideTimer = null;
  }
}

function syncOverlayVisibility(now, fallbackUntil = 0) {
  clearOverlayHideTimer();
  const until = overlayHasAnswers && overlayIdle
    ? Infinity : Math.max(overlaySceneUntil ?? 0, overlayHintUntil, fallbackUntil);
  if (until <= now) {
    hideOverlayWindow();
    return;
  }
  showOverlayWindow();
  if (until === Infinity) return;
  const delay = Math.min(2_147_483_647, Math.ceil(until - now) + 250);
  overlayHideTimer = setTimeout(() => {
    overlayHideTimer = null;
    hideOverlayWindow();
  }, delay);
}

function overlayEpochToMs(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return Math.abs(value) < 1e11 ? value * 1000 : value;
}

// Mirrors desktop/src/shared/overlayScene.ts snapshotExpiryInfo() so the
// Electron window can stay visible for persistent items and hide after the
// last expiring item without waiting for a renderer round-trip.
function overlaySnapshotInfo(payload, nowMs) {
  const snapshot = payload && typeof payload.snapshot === "object" && payload.snapshot !== null
    ? payload.snapshot
    : null;
  const items = snapshot && Array.isArray(snapshot.items) ? snapshot.items : [];
  let activeCount = 0;
  let persistent = false;
  let maxExpiresAtMs = null;

  for (const item of items) {
    if (!item || typeof item !== "object") continue;
    if (!Object.prototype.hasOwnProperty.call(item, "expires_at_epoch")) {
      activeCount += 1;
      persistent = true;
      continue;
    }
    const expiresAtMs = overlayEpochToMs(item.expires_at_epoch);
    if (expiresAtMs === null) {
      activeCount += 1;
      persistent = true;
      continue;
    }
    if (expiresAtMs <= nowMs) continue;
    activeCount += 1;
    if (maxExpiresAtMs === null || expiresAtMs > maxExpiresAtMs) maxExpiresAtMs = expiresAtMs;
  }

  const hasItems = activeCount > 0;
  return {
    hasItems,
    persistent,
    maxExpiresAtMs: hasItems && !persistent ? maxExpiresAtMs : null,
  };
}

// ------------------------------------------------------------------ Floating Orb Window
function clampBoundsToDisplay(x, y, width, height) {
  const refPoint = { x: Math.round(x + width / 2), y: Math.round(y + height / 2) };
  const display = screen.getDisplayNearestPoint(refPoint);
  const wa = display.workArea;
  const maxX = wa.x + wa.width - width;
  const maxY = wa.y + wa.height - height;
  return {
    x: Math.round(Math.max(wa.x + 4, Math.min(x, Math.max(wa.x + 4, maxX - 4)))),
    y: Math.round(Math.max(wa.y + 4, Math.min(y, Math.max(wa.y + 4, maxY - 4)))),
    width: Math.round(width),
    height: Math.round(height),
  };
}

function resetHudPosition() {
  if (!hudWin || hudWin.isDestroyed()) return;
  const { width, height } = hudWin.getBounds();
  const wa = screen.getPrimaryDisplay().workArea;
  const x = wa.x + Math.max(4, wa.width - width - 24);
  const y = wa.y + Math.max(4, wa.height - height - 28);
  orbAnchor = { right: x + width, bottom: y + height };
  hudWin.setPosition(x, y, false);
}

function createHudWindow(baseUrl) {
  const display = screen.getPrimaryDisplay();
  const wa = display.workArea;
  const width = ORB_COLLAPSED_SIZE;
  const height = ORB_COLLAPSED_SIZE;
  const x = Math.round(wa.x + wa.width - width - 24);
  const y = Math.round(wa.y + wa.height - height - 28);
  orbAnchor = { right: x + width, bottom: y + height };

  hudWin = new BrowserWindow({
    title: "OpenSkydive HUD",
    // A panel takes keys while the user's application stays active, and gives them back on blur.
    ...(process.platform === "darwin" ? { type: "panel" } : {}),
    icon: createOrbIcon(64),
    x,
    y,
    width,
    height,
    minWidth: 64,
    minHeight: 64,
    transparent: true,
    frame: false,
    thickFrame: false,
    autoHideMenuBar: true,
    resizable: false,
    maximizable: false,
    minimizable: false,
    fullscreenable: false,
    hasShadow: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    show: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  hudWin.removeMenu();
  hardenWebContents(hudWin, baseUrl);
  hudWin.setAlwaysOnTop(true, "pop-up-menu");
  hudWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

  if (RUN_MODE === "real" && !shareHud) {
    try {
      hudWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }

  hudWin.webContents.on("did-fail-load", (_e, code, desc, url) => {
    console.error(`[openskydive] Orb UI failed to load ${url}: (${code}) ${desc}`);
  });
  hudWin.webContents.on("console-message", (event) => {
    if (event.level === "warning" || event.level === "error") {
      console.error(`[orb console] ${event.message}`);
    }
  });

  hudWin.once("ready-to-show", () => {
    if (hudWin && !hudWin.isDestroyed()) {
      hudWin.showInactive();
      console.log("[openskydive] Orb ready at bottom right. Ctrl/Cmd + Shift + Space opens input.");
      if (shareHud) console.log("[openskydive] Screen capture includes the orb, tasks and approval prompts.");
      if (shareSettings) console.log("[openskydive] Settings are visible to screen capture.");
      if (shareSettings && OPEN_SETTINGS_ON_START) openSettingsWindow();
    }
  });

  hudWin.on("close", (ev) => {
    if (!isQuitting) {
      ev.preventDefault();
      hudWin.hide();
    }
  });

  hudWin.loadURL(`${baseUrl}/hud.html`);
  if (process.platform === "win32" && RUN_MODE === "real") {
    hudWin.on("show", syncApprovalKeys);
    hudWin.on("hide", clearApprovalKeys);
    hudWin.on("blur", syncApprovalKeys);
    hudWin.webContents.on("did-start-loading", () => setKeyboardApproval(null));
    hudWin.webContents.on("render-process-gone", () => setKeyboardApproval(null));
  }
  hudWin.on("blur", () => { keyboardTarget = null; });
  hudWin.on("show", refreshTrayMenu);
  hudWin.on("hide", refreshTrayMenu);
  hudWin.on("closed", () => {
    clearApprovalKeys();
    keyboardApproval = keyboardTarget = reviewTarget = null;
    hudWin = null;
  });
}

// ------------------------------------------------------------------ First-run Window
function windowBackground() {
  return nativeTheme?.shouldUseDarkColors ? "#17191d" : "#ffffff";
}

const dataHome = () => process.env.OPENSKYDIVE_HOME || path.join(os.homedir(), ".openskydive");

function openLog() {
  const file = path.join(dataHome(), "logs", "openskydive.log");
  if (fs.existsSync(file)) void shell.openPath(file);
  else void shell.openPath(dataHome());
}

function welcomeMarker() {
  return path.join(app.getPath("userData"), "welcome-complete");
}

// Decide before the daemon starts. Existing profiles and explicit launchers keep their setup.
function needsWelcome() {
  if (RUN_MODE !== "real" || GATEWAY_URL || EMBEDDED_PROVIDER) return false;
  return !fs.existsSync(path.join(dataHome(), "config.json")) && !fs.existsSync(welcomeMarker());
}

function openWelcomeWindow(step = "") {
  if (!uiBaseUrl) return;
  if (welcomeWin && !welcomeWin.isDestroyed()) {
    welcomeWin.show();
    welcomeWin.focus();
    return;
  }
  const wa = screen.getPrimaryDisplay().workArea;
  welcomeWin = new BrowserWindow({
    title: t("Welcome to OpenSkydive"),
    icon: createOrbIcon(64),
    width: Math.min(720, wa.width - 32),
    height: Math.min(680, wa.height - 32),
    minWidth: 520,
    minHeight: 480,
    center: true,
    ...(process.platform === "darwin" ? { titleBarStyle: "hiddenInset" } : {}),
    autoHideMenuBar: true,
    fullscreenable: false,
    show: false,
    backgroundColor: windowBackground(),
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  welcomeWin.removeMenu();
  hardenWebContents(welcomeWin, uiBaseUrl);
  // The Windows tray requires a separate opt-in for the credential entry page.
  if (RUN_MODE === "real" && !shareSetup) {
    try {
      welcomeWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }
  welcomeWin.once("ready-to-show", () => {
    if (welcomeWin && !welcomeWin.isDestroyed()) {
      welcomeWin.show();
      welcomeWin.focus();
    }
  });
  welcomeWin.on("closed", () => { welcomeWin = null; });
  welcomeWin.loadURL(`${uiBaseUrl}/welcome.html${step ? `#${step}` : ""}`);
}

function desktopAccess() {
  const base = { platform: process.platform, packaged: app.isPackaged };
  if (process.platform !== "darwin") return { ...base, permissions: null };
  const state = (granted) => (granted ? "granted" : "missing");
  return {
    ...base,
    permissions: {
      screen: state(systemPreferences.getMediaAccessStatus("screen") === "granted"),
      accessibility: state(systemPreferences.isTrustedAccessibilityClient(false)),
      microphone: state(systemPreferences.getMediaAccessStatus("microphone") === "granted"),
    },
  };
}

// Runs only after a click in the first-run window. macOS decides and stores every grant.
async function requestDesktopAccess(kind) {
  if (process.platform !== "darwin") return;
  const pane = { screen: "ScreenCapture", accessibility: "Accessibility", microphone: "Microphone" }[kind];
  if (!pane) return;
  if (kind === "microphone" && systemPreferences.getMediaAccessStatus("microphone") === "not-determined") {
    await systemPreferences.askForMediaAccess("microphone");
    return;
  }
  if (kind === "accessibility") {
    systemPreferences.isTrustedAccessibilityClient(true);
  } else if (kind === "screen") {
    // Lists the app in System Settings. A zero thumbnail size returns no pixels.
    await desktopCapturer.getSources({ types: ["screen"], thumbnailSize: { width: 0, height: 0 } }).catch(() => []);
  }
  await shell.openExternal(`x-apple.systempreferences:com.apple.preference.security?Privacy_${pane}`);
}

async function restartApp(demo) {
  const args = (process.argv || []).slice(1).filter((arg) => arg !== "--demo");
  if (demo) args.push("--demo");
  else if (RUN_MODE === "demo") delete process.env.OPENSKYDIVE_MODE;
  // The next instance must not find this daemon in another mode on the same port.
  const child = daemonProc;
  if (child) {
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 5000);
      child.once("exit", () => { clearTimeout(timer); resolve(); });
      child.kill();
    });
  }
  isQuitting = true;
  app.relaunch({ args });
  app.quit();
}

// ------------------------------------------------------------------ Standalone Settings Window
let settingsUnsaved = false;

function closeSettingsWindow() {
  if (settingsUnsaved) {
    // The page asks what to do. Closing again goes ahead, so a stuck page can't hold the window open.
    settingsUnsaved = false;
    settingsWin.webContents.send("settings:confirm-close");
    return;
  }
  settingsWin.hide();
}

function openSettingsWindow() {
  if (!uiBaseUrl) return;
  if (settingsWin && !settingsWin.isDestroyed()) {
    if (settingsWin.isMinimized()) settingsWin.restore();
    settingsWin.show();
    settingsWin.focus();
    return;
  }

  const display = screen.getPrimaryDisplay();
  const wa = display.workArea;
  const width = Math.min(640, Math.max(520, wa.width - 48));
  const height = Math.min(820, Math.max(500, wa.height - 48));
  const x = Math.round(wa.x + (wa.width - width) / 2);
  const y = Math.round(wa.y + Math.max(24, (wa.height - height) / 2));

  settingsWin = new BrowserWindow({
    title: t("OpenSkydive Settings"),
    icon: createOrbIcon(64),
    x,
    y,
    width,
    height,
    minWidth: 520,
    minHeight: 500,
    ...(process.platform === "darwin" ? { titleBarStyle: "hiddenInset" } : { frame: false }),
    autoHideMenuBar: true,
    transparent: false,
    resizable: true,
    show: false,
    backgroundColor: windowBackground(),
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  settingsWin.removeMenu();
  hardenWebContents(settingsWin, uiBaseUrl);

  // A tray click can precede the first opening of Settings.
  if (RUN_MODE === "real" && !shareSettings) {
    try {
      settingsWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }

  settingsWin.once("ready-to-show", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.show();
      settingsWin.focus();
    }
  });

  settingsWin.on("close", (ev) => {
    if (!isQuitting) {
      ev.preventDefault();
      closeSettingsWindow();
    }
  });

  settingsWin.on("closed", () => {
    settingsWin = null;
    settingsUnsaved = false;
  });

  settingsWin.loadURL(`${uiBaseUrl}/settings.html`);
}

// ------------------------------------------------------------------ System Tray & Context Menus
function externalIdentity(output) {
  try {
    const { hwnd, pid } = JSON.parse(output);
    return Number.isSafeInteger(hwnd) && hwnd > 0 && Number.isSafeInteger(pid) && pid > 0 && pid !== process.pid
      ? { hwnd, pid } : null;
  } catch {
    return null;
  }
}

function windowsActiveWindow() {
  // Snapshot the keyboard shortcut's source *before* activating the orb.
  try {
    const helper = path.join(__dirname, "winfocus.py");
    return externalIdentity(execFileSync(resolvePythonExecutable(), [helper, "active", String(process.pid)], {
      encoding: "utf8", timeout: 800, windowsHide: true,
    }));
  } catch {
    return null;
  }
}

async function windowsYield(win, target) {
  try {
    const handle = win.getNativeWindowHandle();
    const hud = handle.length === 8 ? handle.readBigUInt64LE() : handle.readUInt32LE();
    if (!hud) return null;
    const args = [path.join(__dirname, "winfocus.py"), "handoff", String(process.pid), String(hud)];
    if (target) args.push(String(target.hwnd), String(target.pid));
    const active = await new Promise((resolve) => {
      execFile(resolvePythonExecutable(), args, { encoding: "utf8", timeout: 1200, windowsHide: true },
        (error, output) => resolve(error ? null : externalIdentity(output)));
    });
    if (!active || (target && (active.hwnd !== target.hwnd || active.pid !== target.pid))) return null;
    return active;
  } catch {
    return null;
  }
}

function showAndFocusInput(focusControl = true) {
  if (process.platform === "win32" && (!hudWin || hudWin.isDestroyed() || !hudWin.isFocused())) {
    keyboardTarget = windowsActiveWindow();
  }
  if (!hudWin || hudWin.isDestroyed()) {
    if (uiBaseUrl) createHudWindow(uiBaseUrl);
  }
  if (hudWin && !hudWin.isDestroyed()) {
    if (keyboardApproval) {
      if (!hudWin.isVisible()) hudWin.showInactive();
      clearApprovalKeys();
      hudWin.setFocusable(true);
      hudWin.webContents.send("hud:approval-shortcut", keyboardApproval.id, "unavailable");
    } else {
      hudWin.show();
    }
    hudWin.focus();
    if (focusControl) hudWin.webContents.send("hud:focus-input");
  }
}

function triggerVoiceInput() {
  // Hands-free speech binds at submission, never to a previous keyboard shortcut.
  if (!hudWin || hudWin.isDestroyed() || !hudWin.isFocused()) keyboardTarget = null;
  if (!hudWin || hudWin.isDestroyed()) {
    if (uiBaseUrl) createHudWindow(uiBaseUrl);
  }
  if (hudWin && !hudWin.isDestroyed()) {
    if (!hudWin.isVisible()) hudWin.showInactive();
    hudWin.webContents.send("hud:toggle-voice");
  }
}

// registerShortcuts() owns these keys. A menu only shows them, in the system's own style.
const globalKey = (key) => ({ accelerator: `CommandOrControl+Shift+${key}`, registerAccelerator: false });

// The HUD owns the names and the current choice. The menus only mirror them and pass a click back.
let policyMenu = null;

function permissionsItem() {
  const items = policyMenu?.items ?? [];
  return {
    label: t("Permissions"),
    enabled: items.length > 0,
    submenu: [
      ...(policyMenu?.locked ? [{ label: t("Stop the task to change permissions"), enabled: false }, { type: "separator" }] : []),
      ...items.map(({ id, name, checked, enabled }) => ({
        label: String(name),
        type: "radio",
        checked: checked === true,
        enabled: enabled === true,
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) hudWin.webContents.send("hud:set-policy", id);
        },
      })),
    ],
  };
}

function applyLanguage(value) {
  if (value !== "" && !languages().includes(value)) return false;
  const prev = language;
  fs.writeFileSync(languageFile(), `${value}\n`);
  loadLanguage();
  refreshTrayMenu();
  if (language === prev) return false;
  if (tray) tray.setToolTip(trayTip());
  if (settingsWin && !settingsWin.isDestroyed()) settingsWin.setTitle?.(t("OpenSkydive Settings"));
  if (welcomeWin && !welcomeWin.isDestroyed()) welcomeWin.setTitle?.(t("Welcome to OpenSkydive"));
  let deferred = false;
  if (hudWin && !hudWin.isDestroyed()) {
    if (policyMenu?.locked) deferred = true;
    else hudWin.webContents.reload?.();
  }
  if (settingsWin && !settingsWin.isDestroyed()) {
    if (settingsUnsaved) deferred = true;
    else settingsWin.webContents.reload?.();
  }
  if (welcomeWin && !welcomeWin.isDestroyed()) {
    welcomeWin.webContents.reload?.();
  }
  return deferred;
}

function languageMenuItem() {
  const choice = languageChoice();
  const known = languages();
  return {
    label: t("Interface language"),
    submenu: [
      {
        label: t("System language"),
        type: "radio",
        checked: choice === "",
        click: () => { applyLanguage(""); },
      },
      ...known.map((id) => ({
        label: LANGUAGE_NAMES[id] || id,
        type: "radio",
        checked: choice === id,
        click: () => { applyLanguage(id); },
      })),
    ],
  };
}

// Only a native menu click can change capture protection during a session.
function setRemoteVisibility(visible, setup = false) {
  const windows = [
    [settingsWin, visible], [welcomeWin, setup],
    [overlayWin, visible], [hudWin, visible],
  ];
  let failed = false;
  for (const [win, shared] of windows) {
    if (!win || win.isDestroyed()) continue;
    try {
      win.setContentProtection(!shared);
      if (win.isContentProtected?.() === shared) failed = true;
    } catch {
      failed = true;
    }
  }
  if (failed) {
    // A partially applied change must not leave a sensitive window exposed.
    for (const [win] of windows) {
      if (!win || win.isDestroyed()) continue;
      try {
        win.setContentProtection(true);
        if (win.isContentProtected?.() === false) win.hide();
      } catch {
        win.hide();
      }
    }
    visible = setup = false;
    dialog.showErrorBox("OpenSkydive", t("Could not change remote visibility. Check your screen sharing app before continuing."));
  }
  shareHud = shareOverlay = shareSettings = visible;
  shareSetup = setup;
  if (process.platform === "darwin") {
    // The setup guide is left out, so it needs a new choice after each start.
    try {
      fs.writeFileSync(remoteVisibilityFile(), visible ? "1\n" : "0\n");
    } catch {
      dialog.showErrorBox("OpenSkydive", t("Could not save this choice. It applies until you quit OpenSkydive."));
    }
  }
  refreshTrayMenu();
  for (const win of [hudWin, settingsWin]) {
    if (win && !win.isDestroyed()) {
      win.webContents.send("skydive:sharing", visible);
    }
  }
}

function remoteVisibilityItems() {
  if (RUN_MODE !== "real" || !REMOTE_SWITCH) return [];
  const visible = shareHud && shareOverlay && shareSettings;
  const items = [{
    label: t("Show the orb, annotations and Settings on remote desktop"),
    type: "checkbox",
    checked: visible,
    click: () => setRemoteVisibility(!visible),
  }];
  if (visible) items.push({
    label: t("Also show the setup guide"),
    type: "checkbox",
    checked: shareSetup,
    click: () => setRemoteVisibility(true, !shareSetup),
  });
  return items;
}

function togglePin() {
  const next = !hudWin.isAlwaysOnTop();
  hudWin.setAlwaysOnTop(next, next ? "pop-up-menu" : "normal");
  hudWin.webContents.send("hud:pin-changed", next);
  refreshTrayMenu();
}

// macOS shows one stored menu on every click. Other systems build a new one for each right click.
function refreshTrayMenu() {
  if (tray && process.platform === "darwin") tray.setContextMenu(buildTrayMenu());
}

const trayTip = () => (process.platform === "darwin"
  ? "OpenSkydive" : t("OpenSkydive · Click to type · Right-click for the menu"));

// A finished drawing covers every window until someone clears it, so both menus offer that.
const clearDrawingsItem = () => ({
  label: t("Clear drawings from the screen"),
  click: () => {
    if (hudWin && !hudWin.isDestroyed()) hudWin.webContents.send("hud:clear-drawings");
  },
});

function buildTrayMenu() {
  const visible = Boolean(hudWin && !hudWin.isDestroyed() && hudWin.isVisible());
  const pinned = Boolean(hudWin && !hudWin.isDestroyed() && hudWin.isAlwaysOnTop());
  return Menu.buildFromTemplate([
    {
      label: t("Type an instruction"),
      ...globalKey("Space"),
      click: () => showAndFocusInput(),
    },
    {
      label: t("Voice input"),
      ...globalKey("V"),
      click: () => triggerVoiceInput(),
    },
    {
      label: t("Stop the task now"),
      ...globalKey("X"),
      click: () => {
        if (hudWin && !hudWin.isDestroyed()) {
          hudWin.webContents.send("hud:emergency-stop", { reason: "tray" });
        }
      },
    },
    clearDrawingsItem(),
    { type: "separator" },
    permissionsItem(),
    { type: "separator" },
    {
      label: t("Move the orb back to the bottom right"),
      click: () => {
        resetHudPosition();
        showAndFocusInput();
      },
    },
    {
      label: visible ? t("Hide the orb") : t("Show the orb"),
      click: () => {
        if (!hudWin || hudWin.isDestroyed()) {
          if (uiBaseUrl) createHudWindow(uiBaseUrl);
          return;
        }
        if (hudWin.isVisible()) {
          hudWin.hide();
        } else {
          hudWin.showInactive();
        }
      },
    },
    {
      label: t("Keep the orb on top"),
      type: "checkbox",
      checked: pinned,
      click: () => {
        if (!hudWin || hudWin.isDestroyed()) return;
        togglePin();
      },
    },
    ...remoteVisibilityItems(),
    { type: "separator" },
    {
      label: t("Settings…"),
      click: () => openSettingsWindow(),
    },
    languageMenuItem(),
    ...(RUN_MODE === "demo"
      ? [{ label: t("Leave the demo and use the real desktop"), click: () => restartApp(false) }]
      : [{ label: t("Setup guide…"), click: () => openWelcomeWindow() }]),
    {
      label: t("Web console"),
      click: () => shell.openExternal(daemonToken ? `${DAEMON_HTTP}/#token=${daemonToken}` : DAEMON_HTTP),
    },
    {
      label: t("Open the log"),
      click: openLog,
    },
    { type: "separator" },
    {
      label: t("Quit OpenSkydive"),
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
}

function createSystemTray() {
  if (tray) return;
  // macOS menu bar items are 18 points tall.
  tray = new Tray(process.platform === "darwin" ? createOrbIcon(36, 2) : createOrbIcon(32));
  tray.setToolTip(trayTip());
  tray.on("click", () => {
    showAndFocusInput();
  });
  tray.on("right-click", () => {
    tray.popUpContextMenu(buildTrayMenu());
  });
  refreshTrayMenu();
}

// ------------------------------------------------------------------ Global Shortcuts & IPC
function clearApprovalKeys() {
  if (!approvalKeys) return;
  for (const key of approvalKeys.registered) globalShortcut.unregister(key);
  approvalKeys = null;
}

function setKeyboardApproval(id, shortcuts) {
  if (!id && !keyboardApproval) return;
  if (keyboardApproval && keyboardApproval.id !== id) keyboardTarget = null;
  keyboardApproval = id ? { id, shortcuts } : null;
  if (!keyboardApproval && hudWin && !hudWin.isDestroyed()) hudWin.setFocusable(true);
  syncApprovalKeys();
}

function syncApprovalKeys() {
  clearApprovalKeys();
  const win = hudWin;
  if (!keyboardApproval || !win || win.isDestroyed()) return;
  // A button click must not activate the orb. Explicitly opening the input
  // re-enables focus until the user returns to the target application.
  win.setFocusable(win.isFocused());
  if (!win.isVisible() || win.isFocused() || !keyboardApproval.shortcuts) return;
  const { id } = keyboardApproval;
  const send = (action) => win.webContents.send("hud:approval-shortcut", id, action);
  // Identity also invalidates callbacks from before a hide/show of the same request.
  const binding = approvalKeys = { registered: [], checking: false };
  const active = () => binding === approvalKeys && win.isVisible() && !win.isFocused();
  const decide = async (allow) => {
    if (!active()) return;
    if (!allow) {
      clearApprovalKeys();
      send("deny");
      return;
    }
    if (binding.checking || focusPending) return;
    binding.checking = true;
    // globalShortcut fires on key-down. Do not send modified input to the target.
    const released = await new Promise((resolve) => {
      execFile(resolvePythonExecutable(), [path.join(__dirname, "winfocus.py"), "released"],
        { encoding: "utf8", timeout: 2000, windowsHide: true },
        (error, output) => resolve(!error && output?.trim() === "true"));
    }).catch(() => false);
    if (!active()) return;
    binding.checking = false;
    if (!released) clearApprovalKeys();
    send(released ? "allow" : "held");
  };
  try {
    for (const [key, allow] of [["Control+Shift+Y", true], ["Control+Shift+N", false]]) {
      if (!globalShortcut.register(key, () => decide(allow))) break;
      binding.registered.push(key);
    }
  } catch {
    // A failed registration leaves both buttons available.
  }
  if (binding.registered.length !== 2) clearApprovalKeys();
  send(approvalKeys ? "ready" : "unavailable");
}

function registerShortcuts() {
  globalShortcut.register("CommandOrControl+Shift+Space", () => {
    if (!hudWin || hudWin.isDestroyed()) return;
    // The orb starts expanded without focus. The first shortcut should
    // accept typing, even though the popover is already visible.
    if (!hudWin.isVisible() || !hudWin.isFocused()) {
      showAndFocusInput();
    } else {
      hudWin.webContents.send("hud:toggle-input");
    }
  });

  globalShortcut.register("CommandOrControl+Shift+V", () => {
    triggerVoiceInput();
  });

  globalShortcut.register("CommandOrControl+Shift+X", () => {
    if (hudWin && !hudWin.isDestroyed()) {
      hudWin.webContents.send("hud:emergency-stop", { reason: "hotkey" });
    }
  });
}

function setupIpc() {
  ipcMain.handle("skydive:config", () => ({
    daemonHttp: DAEMON_HTTP,
    daemonWs: DAEMON_WS,
    ...(daemonToken ? { daemonToken } : {}),
    runMode: RUN_MODE,
    shareHud,
    shareSettings,
    platform: process.platform,
    alwaysOnTop: hudWin && !hudWin.isDestroyed() ? hudWin.isAlwaysOnTop() : true,
  }));

  ipcMain.on("skydive:language", (event) => {
    event.returnValue = { language, choice: languageChoice() };
  });

  const fromSettings = (event) => Boolean(settingsWin && !settingsWin.isDestroyed() && event.sender === settingsWin.webContents);
  const fromWelcome = (event) => Boolean(welcomeWin && !welcomeWin.isDestroyed() && event.sender === welcomeWin.webContents);
  // Returns true when live reload was deferred (active task or unsaved settings).
  ipcMain.handle("settings:language", (event, value) => {
    if (!fromSettings(event) && !fromWelcome(event)) return false;
    return applyLanguage(value);
  });
  ipcMain.on("settings:relaunch", (event) => {
    if (fromSettings(event) || fromWelcome(event)) void restartApp(RUN_MODE === "demo");
  });

  ipcMain.on("hud:set-layout", (_event, layout) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const width = Math.max(ORB_COLLAPSED_SIZE, Math.min(540, Math.round(Number(layout?.width || ORB_COLLAPSED_SIZE))));
    const height = Math.max(ORB_COLLAPSED_SIZE, Math.min(560, Math.round(Number(layout?.height || ORB_COLLAPSED_SIZE))));
    const cur = hudWin.getBounds();
    if (!orbAnchor) {
      orbAnchor = { right: cur.x + cur.width, bottom: cur.y + cur.height };
    }
    const targetX = orbAnchor.right - width;
    const targetY = orbAnchor.bottom - height;
    const clamped = clampBoundsToDisplay(targetX, targetY, width, height);
    // A progress update can recalculate an unchanged layout for every
    // mark. Toggling resizability can activate or briefly hide the HUD.
    if (sameBounds(cur, clamped)) return;
    const wasFocused = hudWin.isFocused();
    hudWin.setResizable(true);
    hudWin.setBounds(clamped, false);
    hudWin.setResizable(false);
    if (!wasFocused && process.platform === "win32" && hudWin.isFocused()) {
      hudWin.hide();
      hudWin.showInactive();
    }
  });

  ipcMain.on("hud:move-by", (_event, delta) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const dx = Math.round(Number(delta?.dx || 0));
    const dy = Math.round(Number(delta?.dy || 0));
    if (dx === 0 && dy === 0) return;
    const cur = hudWin.getBounds();
    const clamped = clampBoundsToDisplay(cur.x + dx, cur.y + dy, cur.width, cur.height);
    hudWin.setPosition(clamped.x, clamped.y, false);
    orbAnchor = { right: clamped.x + clamped.width, bottom: clamped.y + clamped.height };
  });

  ipcMain.on("hud:dodge-point", (_event, pos) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const rawX = Number(pos?.x);
    const rawY = Number(pos?.y);
    if (!Number.isFinite(rawX) || !Number.isFinite(rawY)) return;
    const dip = typeof screen.screenToDipPoint === "function"
      ? screen.screenToDipPoint({ x: Math.round(rawX), y: Math.round(rawY) })
      : { x: Math.round(rawX), y: Math.round(rawY) };
    const cur = hudWin.getBounds();
    const pad = 12;
    const covers = rect => dip.x >= rect.x - pad && dip.x <= rect.x + rect.width + pad &&
      dip.y >= rect.y - pad && dip.y <= rect.y + rect.height + pad;
    if (!covers(cur)) return;
    const display = typeof screen.getDisplayNearestPoint === "function"
      ? screen.getDisplayNearestPoint(dip)
      : screen.getPrimaryDisplay();
    const area = display.workArea;
    const farEdge = (point, origin, span, size) =>
      point >= origin + span / 2 ? origin + 16 : origin + span - size - 16;
    const x = farEdge(dip.x, area.x, area.width, cur.width);
    let clamped = clampBoundsToDisplay(x, cur.y, cur.width, cur.height);
    if (covers(clamped)) {
      const y = farEdge(dip.y, area.y, area.height, cur.height);
      clamped = clampBoundsToDisplay(cur.x, y, cur.width, cur.height);
      if (covers(clamped)) return;
    }
    hudWin.setPosition(clamped.x, clamped.y, false);
    orbAnchor = { right: clamped.x + clamped.width, bottom: clamped.y + clamped.height };
  });

  ipcMain.on("hud:policy-menu", (event, menu) => {
    if (!hudWin || hudWin.isDestroyed() || event.sender !== hudWin.webContents) return;
    policyMenu = Array.isArray(menu?.items) ? menu : null;
    refreshTrayMenu();
  });

  ipcMain.on("hud:context-menu", (_event, state) => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const st = state || {};
    const template = [
      {
        label: st.expanded ? t("Close the input box") : t("Type an instruction"),
        ...globalKey("Space"),
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            if (keyboardApproval) showAndFocusInput(false);
            else hudWin.focus();
            hudWin.webContents.send("hud:toggle-input");
          }
        },
      },
      {
        label: st.micOn ? t("Stop recording and transcribe") : t("Voice input"),
        ...globalKey("V"),
        click: () => triggerVoiceInput(),
      },
    ];

    if (st.active) {
      template.push({ type: "separator" });
      if (st.paused) {
        template.push({
          label: t("▶ Resume the task"),
          click: () => {
            if (hudWin && !hudWin.isDestroyed()) {
              hudWin.webContents.send("hud:toggle-pause-resume");
            }
          },
        });
      }
      template.push({
        label: t("■ Stop the task now"),
        ...globalKey("X"),
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            hudWin.webContents.send("hud:emergency-stop", { reason: "context_menu" });
          }
        },
      });
    }

    template.push(
      { type: "separator" },
      clearDrawingsItem(),
      permissionsItem(),
      {
        label: t("Settings…"),
        click: () => openSettingsWindow(),
      },
      {
        label: t("Keep the orb on top"),
        type: "checkbox",
        checked: Boolean(hudWin.isAlwaysOnTop()),
        click: () => {
          if (!hudWin || hudWin.isDestroyed()) return;
          togglePin();
        },
      },
      {
        label: t("Record trajectory data (IR)"),
        type: "checkbox",
        checked: Boolean(st.recording),
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) {
            hudWin.webContents.send("hud:toggle-recording");
          }
        },
      },
      {
        label: t("Hide the orb to the tray"),
        click: () => {
          if (hudWin && !hudWin.isDestroyed()) hudWin.hide();
        },
      },
      { type: "separator" },
      {
        label: t("Quit OpenSkydive"),
        click: () => {
          isQuitting = true;
          app.quit();
        },
      },
    );

    const menu = Menu.buildFromTemplate(template);
    menu.popup({ window: hudWin });
  });

  ipcMain.on("settings:open", () => {
    openSettingsWindow();
  });

  ipcMain.on("skydive:open-key-page", (event, service) => {
    if ((fromWelcome(event) || fromSettings(event)) && Object.hasOwn(KEY_PAGES, service)) void shell.openExternal(KEY_PAGES[service]);
  });
  ipcMain.on("skydive:open-log", (event) => { if (fromWelcome(event) || fromSettings(event)) openLog(); });
  ipcMain.on("welcome:open", () => openWelcomeWindow("model"));
  ipcMain.handle("welcome:access", () => desktopAccess());
  ipcMain.handle("welcome:request-access", async (event, kind) => {
    if (fromWelcome(event)) await requestDesktopAccess(kind);
  });
  ipcMain.on("welcome:start-demo", (event) => { if (fromWelcome(event)) void restartApp(true); });
  ipcMain.on("welcome:relaunch", (event) => { if (fromWelcome(event)) void restartApp(false); });
  ipcMain.on("welcome:finish", (event, openInput) => {
    if (!fromWelcome(event)) return;
    try {
      fs.writeFileSync(welcomeMarker(), "1\n");
    } catch (error) {
      console.error(`[openskydive] could not record the first run: ${error.message}`);
    }
    welcomeWin.close();
    if (openInput === true) showAndFocusInput();
  });

  ipcMain.on("settings:close", () => {
    if (settingsWin && !settingsWin.isDestroyed()) closeSettingsWindow();
  });
  ipcMain.on("settings:unsaved", (event, unsaved) => {
    if (fromSettings(event)) settingsUnsaved = unsaved === true;
  });

  ipcMain.on("settings:minimize", () => {
    if (settingsWin && !settingsWin.isDestroyed()) {
      settingsWin.minimize();
    }
  });

  ipcMain.on("hud:minimize", () => {
    if (hudWin && !hudWin.isDestroyed()) hudWin.hide();
  });

  ipcMain.on("hud:keyboard-approval", (event, id, shortcuts) => {
    if (process.platform !== "win32" || RUN_MODE !== "real") return;
    if (!hudWin || hudWin.isDestroyed() || event.sender !== hudWin.webContents) return;
    setKeyboardApproval(typeof id === "string" && id ? id : null, shortcuts === true);
  });

  ipcMain.on("hud:edit-approval", (event, id) => {
    if (keyboardApproval && id === keyboardApproval.id && hudWin && event.sender === hudWin.webContents) {
      showAndFocusInput(false);
    }
  });

  // A button in the HUD can itself become the active typing target. Yield
  // focus before dispatching task text, corrections or an approved input.
  ipcMain.handle("hud:yield-focus", async (event, review = false, approvalId) => {
    const win = hudWin;
    if (focusPending || approvalKeys?.checking || !win || win.isDestroyed() || event.sender !== win.webContents) return false;
    const windows = process.platform === "win32";
    const approving = windows && RUN_MODE === "real" && Boolean(approvalId);
    if (approving && approvalId !== keyboardApproval?.id) return false;
    const target = windows && (review ? reviewTarget : win.isFocused() && keyboardTarget);
    if (!review) reviewTarget = null;
    focusPending = true;
    try {
      // Keep the settings draft, without making it the first observation.
      for (const page of [settingsWin, welcomeWin]) {
        if (page && !page.isDestroyed() && page.isVisible()) page.hide();
      }
      const releaseHud = async () => {
        if (!win.isFocused()) return;
        win.blur();
        if (win.isFocused()) {
          win.hide();
          win.showInactive();
        }
        await new Promise((resolve) => setTimeout(resolve, 45));
      };
      if (!target) await releaseHud();
      if (win !== hudWin || win.isDestroyed()) return false;
      // New tasks may start on the desktop. A shortcut approval must have
      // a stable destination, even when there was no recorded target.
      let active = null;
      if (windows && (target || approving)) active = await windowsYield(win, target);
      if (win !== hudWin || win.isDestroyed()) return false;
      if (win.isFocused()) await releaseHud();
      if (win.isFocused() || (settingsWin && !settingsWin.isDestroyed() && settingsWin.isVisible())) return false;
      keyboardTarget = null;
      if (approving && (!active || approvalId !== keyboardApproval?.id)) return false;
      reviewTarget = review || approving ? null : active;
      return true;
    } finally {
      focusPending = false;
    }
  });

  ipcMain.on("hud:release-focus", (event) => {
    if (!hudWin || hudWin.isDestroyed() || event.sender !== hudWin.webContents || focusPending) return;
    keyboardTarget = null;
    if (hudWin.isFocused()) {
      if (process.platform === "win32") {
        hudWin.hide();
        hudWin.showInactive();
      } else {
        hudWin.blur();
      }
    }
  });

  ipcMain.on("hud:toggle-pin", () => {
    if (hudWin && !hudWin.isDestroyed()) togglePin();
  });

  ipcMain.on("hud:open-inspector", () => {
    shell.openExternal(daemonToken ? `${DAEMON_HTTP}/#token=${daemonToken}` : DAEMON_HTTP);
  });

  ipcMain.on("hud:quit", () => {
    isQuitting = true;
    app.quit();
  });

  ipcMain.on("overlay:interactive", (event, enabled) => {
    if (overlayWin && event.sender === overlayWin.webContents) setOverlayInteractive(enabled);
  });
  ipcMain.on("overlay:answers", (event, visible) => {
    if (!overlayWin || event.sender !== overlayWin.webContents) return;
    overlayHasAnswers = visible === true;
    syncOverlayVisibility(Date.now());
  });
  ipcMain.on("overlay:edit", (event, edit) => {
    if (!overlayWin || event.sender !== overlayWin.webContents || !overlayIdle ||
        !hudWin || hudWin.isDestroyed() || typeof edit?.group_id !== "string") return;
    if (edit.remove !== true && (!Number.isSafeInteger(edit.dx) || !Number.isSafeInteger(edit.dy))) return;
    hudWin.webContents.send("hud:edit-drawing", { group_id: edit.group_id,
      ...(edit.remove === true ? { remove: true } : { dx: edit.dx, dy: edit.dy }) });
  });
  ipcMain.on("overlay:push", (_event, payload) => {
    if (!overlayWin || overlayWin.isDestroyed()) return;
    const kind = payload && payload.kind;
    // The renderer has all current marks once it receives its first snapshot.
    // A later action receipt must never flash a second visual or reopen an
    // expired window. Manual annotations and pointer hints remain independent.
    if (kind === "overlay_action" && overlaySceneUntil !== null) return;
    overlayWin.webContents.send("overlay:event", payload);
    const now = Date.now();
    if (kind === "answer") {
      overlayHasAnswers = true;
    } else if (kind === "state") {
      overlayIdle = payload.state === "idle";
      if (!overlayIdle) setOverlayInteractive(false);
      if (!overlayHasAnswers) return;
    } else if (kind === "auto_overlay" || kind === "annotation") {
      const ttl = Number(payload.item?.ttl_ms || payload.annotation?.ttl_ms);
      const fallback = kind === "annotation" ? 4000 : 1400;
      const duration = Number.isFinite(ttl) ? Math.max(900, ttl) : fallback;
      overlayHintUntil = Math.max(overlayHintUntil, overlayEpochToMs(payload.expires_at) ?? now + duration);
    } else if (kind === "overlay_snapshot") {
      const info = overlaySnapshotInfo(payload, now);
      overlaySceneUntil = info.hasItems ? (info.persistent ? Infinity : info.maxExpiresAtMs) : 0;
    } else if (kind === "overlay_action") {
      const action = payload.action || payload.norm_action;
      if (action?.type === "clear") {
        overlayHintUntil = 0;
      } else if (["annotate", "ink", "ink_move", "ink_down", "ink_up", "append", "fill"].includes(action?.type)) {
        syncOverlayVisibility(now, now + Math.max(900, Number(action.ttl_ms) || 4000));
        return;
      } else {
        return;
      }
    } else if (kind === "clear" || kind === "annotation_clear") {
      const kept = overlaySnapshotInfo(payload, now).persistent;
      if (kept || overlaySceneUntil !== null) overlaySceneUntil = kept ? Infinity : 0;
      overlayHintUntil = 0;
    } else {
      return;
    }
    syncOverlayVisibility(now);
  });
}

// ------------------------------------------------------------------ Lifecycle
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    showAndFocusInput();
  });

  app.whenReady().then(async () => {
    // macOS routes copy, paste and quit through the application menu.
    Menu.setApplicationMenu(process.platform === "darwin"
      ? Menu.buildFromTemplate([{ role: "appMenu" }, { role: "editMenu" }, { role: "windowMenu" }])
      : null);
    // Allow microphone access seamlessly for voice input.
    session.defaultSession.setPermissionRequestHandler((_webContents, permission, callback) => {
      if (permission === "media" || permission === "audioCapture") {
        callback(true);
        return;
      }
      callback(false);
    });

    loadLanguage();
    setupIpc();
    const firstRun = needsWelcome();
    const baseUrl = await startDistStaticServer();
    console.log(`[openskydive] UI server ready at ${baseUrl}`);
    try {
      await ensureDaemonRunning();
    } catch (error) {
      dialog.showErrorBox("OpenSkydive", error.message);
      app.quit();
      return;
    }
    configureCaptureVisibility();
    if (RUN_MODE === "real") createOverlayWindow(baseUrl);
    createHudWindow(baseUrl);
    createSystemTray();
    registerShortcuts();
    if (firstRun) openWelcomeWindow();

    app.on("activate", () => {
      showAndFocusInput();
    });

    // Remote sessions can remove a display or change the primary display's scale.
    const refreshDisplays = () => {
      if (hudWin && !hudWin.isDestroyed()) {
        const b = hudWin.getBounds();
        const visible = screen.getAllDisplays().some(({ workArea: w }) =>
          b.x >= w.x && b.y >= w.y && b.x + b.width <= w.x + w.width && b.y + b.height <= w.y + w.height
        );
        if (!visible) resetHudPosition();
      }
      if (overlayWin && !overlayWin.isDestroyed()) {
        const { x, y, width, height } = screen.getPrimaryDisplay().bounds;
        setOverlayBounds(overlayWin, { x, y, width, height });
      }
    };
    screen.on("display-removed", refreshDisplays);
    screen.on("display-metrics-changed", refreshDisplays);
  });

  app.on("before-quit", () => {
    isQuitting = true;
  });

  app.on("will-quit", () => {
    globalShortcut.unregisterAll();
    if (tray) {
      tray.destroy();
      tray = null;
    }
    if (staticServer) {
      try {
        staticServer.close();
      } catch (_) {
        // ignore
      }
    }
    if (daemonProc && !daemonProc.killed) {
      try {
        daemonProc.kill();
      } catch (_) {
        // ignore
      }
    }
  });

  app.on("window-all-closed", () => {
    // Keep alive in system tray until explicit Quit.
  });
}
