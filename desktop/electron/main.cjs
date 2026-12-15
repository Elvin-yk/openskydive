"use strict";

const path = require("node:path");
const fs = require("node:fs");
const http = require("node:http");
const { spawn } = require("node:child_process");
const {
  app,
  BrowserWindow,
  globalShortcut,
  ipcMain,
  screen,
  shell,
} = require("electron");

const DAEMON_HOST = process.env.OPENSKYDIVE_DAEMON_HOST || "127.0.0.1";
const DAEMON_PORT = Number(process.env.OPENSKYDIVE_DAEMON_PORT || 8765);
const DAEMON_HTTP = `http://${DAEMON_HOST}:${DAEMON_PORT}`;
const DAEMON_WS = `ws://${DAEMON_HOST}:${DAEMON_PORT}/ws`;
const RUN_MODE = (process.env.OPENSKYDIVE_MODE || "demo").toLowerCase();
const GATEWAY_URL = process.env.OPENSKYDIVE_GATEWAY_URL || "";
const GATEWAY_TOKEN = process.env.OPENSKYDIVE_GATEWAY_TOKEN || "";
const REALTIME_MODE = (process.env.OPENSKYDIVE_REALTIME || "0") === "1";
const EMBEDDED_PROVIDER = process.env.OPENSKYDIVE_PROVIDER || "";
const AUTO_SPAWN = (process.env.OPENSKYDIVE_AUTO_SPAWN || "1") !== "0";
const VITE_DEV_URL = process.env.VITE_DEV_SERVER_URL || "";

let hudWin = null;
let overlayWin = null;
let daemonProc = null;
let staticServer = null;
let uiBaseUrl = "";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".json": "application/json; charset=utf-8",
};

function startDistStaticServer() {
  return new Promise((resolve, reject) => {
    if (VITE_DEV_URL) {
      uiBaseUrl = VITE_DEV_URL.replace(/\/$/, "");
      resolve(uiBaseUrl);
      return;
    }
    const distDir = path.resolve(__dirname, "..", "dist");
    const distReal = fs.existsSync(distDir) ? fs.realpathSync(distDir) : distDir;

    staticServer = http.createServer((req, res) => {
      try {
        const parsed = new URL(req.url || "/", "http://127.0.0.1");
        let pathname = decodeURIComponent(parsed.pathname || "/");
        if (pathname.includes("\0")) {
          res.writeHead(400);
          res.end("Bad request");
          return;
        }
        if (pathname === "/" || pathname === "") {
          pathname = "/hud.html";
        }
        const relPosix = pathname.replace(/^\/+/, "");
        const candidate = path.resolve(distReal, relPosix);
        if (!fs.existsSync(candidate)) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const fileReal = fs.realpathSync(candidate);
        const rel = path.relative(distReal, fileReal);
        if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
          res.writeHead(403);
          res.end("Forbidden");
          return;
        }
        const stat = fs.statSync(fileReal);
        if (!stat.isFile()) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const ext = path.extname(fileReal).toLowerCase();
        res.writeHead(200, {
          "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
          "Cache-Control": "no-cache",
        });
        const stream = fs.createReadStream(fileReal);
        stream.on("error", () => {
          if (!res.headersSent) {
            res.writeHead(500);
          }
          res.end();
        });
        stream.pipe(res);
      } catch (_) {
        if (!res.headersSent) {
          res.writeHead(400);
        }
        res.end("Bad request");
      }
    });

    staticServer.on("error", reject);
    staticServer.listen(0, "127.0.0.1", () => {
      const addr = staticServer.address();
      uiBaseUrl = `http://127.0.0.1:${addr.port}`;
      resolve(uiBaseUrl);
    });
  });
}

function resolvePythonExecutable() {
  if (process.env.OPENSKYDIVE_PYTHON && fs.existsSync(process.env.OPENSKYDIVE_PYTHON)) {
    return process.env.OPENSKYDIVE_PYTHON;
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
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensureDaemonRunning() {
  if (await checkDaemonHealth()) {
    return;
  }
  if (!AUTO_SPAWN) {
    return;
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
  }
  if (REALTIME_MODE) {
    args.push("--realtime");
  }
  if (GATEWAY_URL) {
    args.push("--gateway-url", GATEWAY_URL);
  } else {
    args.push("--embedded-gateway");
    if (EMBEDDED_PROVIDER) {
      args.push("--provider", EMBEDDED_PROVIDER);
    }
  }

  // Pass secrets exclusively via child env, never argv/stdout logs.
  const childEnv = { ...process.env, PYTHONUTF8: "1" };
  if (GATEWAY_TOKEN) {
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

  for (let i = 0; i < 40; i += 1) {
    if (exitedEarly) {
      return;
    }
    if (await checkDaemonHealth()) {
      return;
    }
    await new Promise((r) => setTimeout(r, 200));
  }
}

function hardenWebContents(win, allowedOrigin) {
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (ev, url) => {
    if (!url.startsWith(allowedOrigin)) {
      ev.preventDefault();
    }
  });
}

function createOverlayWindow(baseUrl) {
  if (RUN_MODE === "demo") {
    return;
  }
  const display = screen.getPrimaryDisplay();
  const { x, y, width, height } = display.bounds;

  overlayWin = new BrowserWindow({
    x,
    y,
    width,
    height,
    transparent: true,
    frame: false,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    focusable: false,
    skipTaskbar: true,
    hasShadow: false,
    alwaysOnTop: true,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  hardenWebContents(overlayWin, baseUrl);
  overlayWin.setIgnoreMouseEvents(true, { forward: true });
  overlayWin.setAlwaysOnTop(true, "floating");
  overlayWin.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  // Exclude full-screen overlay from capture frames by default (openskydive.vision.v1 §1.3).
  if (process.env.OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE !== "1") {
    try {
      overlayWin.setContentProtection(true);
    } catch (_) {
      // ignore if unsupported
    }
  }

  overlayWin.loadURL(`${baseUrl}/overlay.html`);
  overlayWin.on("closed", () => {
    overlayWin = null;
  });
}

function createHudWindow(baseUrl) {
  const display = screen.getPrimaryDisplay();
  const workArea = display.workArea;
  const width = RUN_MODE === "demo" ? 820 : 700;
  const height = RUN_MODE === "demo" ? 680 : 420;
  const x = Math.round(workArea.x + (workArea.width - width) / 2);
  const y = Math.round(workArea.y + Math.max(24, (workArea.height - height) / 3));

  hudWin = new BrowserWindow({
    title: "OpenSkydive Client",
    x,
    y,
    width,
    height,
    minWidth: 520,
    minHeight: 260,
    transparent: false,
    frame: false,
    resizable: true,
    alwaysOnTop: RUN_MODE === "real",
    skipTaskbar: false,
    show: true,
    backgroundColor: "#0b0f19",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  hardenWebContents(hudWin, baseUrl);

  if (RUN_MODE === "real") {
    hudWin.setAlwaysOnTop(true, "pop-up-menu");
  }

  // Keep HUD visible by default even over RDP/screen-share; opt into capture exclusion explicitly.
  if (RUN_MODE === "real" && process.env.OPENSKYDIVE_EXCLUDE_HUD_CAPTURE === "1") {
    try {
      hudWin.setContentProtection(true);
    } catch (_) {
      // ignore
    }
  }

  hudWin.webContents.on("did-fail-load", (_e, code, desc, url) => {
    console.error(`[openskydive] HUD failed to load ${url}: (${code}) ${desc}`);
  });
  hudWin.webContents.on("console-message", (_e, level, msg) => {
    if (level >= 2) {
      console.error(`[hud console] ${msg}`);
    }
  });

  hudWin.once("ready-to-show", () => {
    if (hudWin && !hudWin.isDestroyed()) {
      hudWin.show();
      hudWin.focus();
    }
  });

  hudWin.loadURL(`${baseUrl}/hud.html`);
  hudWin.on("closed", () => {
    hudWin = null;
    if (overlayWin && !overlayWin.isDestroyed()) {
      overlayWin.close();
    }
  });
}

function registerShortcuts() {
  globalShortcut.register("CommandOrControl+Shift+Space", () => {
    if (!hudWin || hudWin.isDestroyed()) return;
    if (hudWin.isVisible() && hudWin.isFocused()) {
      hudWin.hide();
    } else {
      hudWin.show();
      hudWin.focus();
      hudWin.webContents.send("hud:focus-input");
    }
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
    runMode: RUN_MODE,
    platform: process.platform,
    alwaysOnTop: hudWin ? hudWin.isAlwaysOnTop() : false,
  }));

  ipcMain.on("hud:minimize", () => {
    if (hudWin && !hudWin.isDestroyed()) hudWin.minimize();
  });

  ipcMain.on("hud:toggle-pin", () => {
    if (!hudWin || hudWin.isDestroyed()) return;
    const next = !hudWin.isAlwaysOnTop();
    hudWin.setAlwaysOnTop(next, next ? (RUN_MODE === "real" ? "pop-up-menu" : "floating") : "normal");
    hudWin.webContents.send("hud:pin-changed", next);
  });

  ipcMain.on("hud:open-inspector", () => {
    shell.openExternal(DAEMON_HTTP);
  });

  ipcMain.on("hud:quit", () => {
    app.quit();
  });

  ipcMain.on("overlay:push", (_event, payload) => {
    if (overlayWin && !overlayWin.isDestroyed()) {
      overlayWin.webContents.send("overlay:event", payload);
    }
  });
}

app.whenReady().then(async () => {
  setupIpc();
  const baseUrl = await startDistStaticServer();
  console.log(`[openskydive] UI server ready at ${baseUrl}`);
  await ensureDaemonRunning();
  createOverlayWindow(baseUrl);
  createHudWindow(baseUrl);
  registerShortcuts();

  app.on("activate", () => {
    if (!hudWin || hudWin.isDestroyed()) {
      if (uiBaseUrl) {
        createOverlayWindow(uiBaseUrl);
        createHudWindow(uiBaseUrl);
      }
    } else {
      hudWin.show();
      hudWin.focus();
    }
  });

  screen.on("display-metrics-changed", () => {
    if (overlayWin && !overlayWin.isDestroyed()) {
      const { x, y, width, height } = screen.getPrimaryDisplay().bounds;
      overlayWin.setBounds({ x, y, width, height });
    }
  });
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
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
  if (process.platform !== "darwin") {
    app.quit();
  }
});
