"use strict";

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("skydiveShell", {
  getConfig: () => ipcRenderer.invoke("skydive:config"),
  minimizeHud: () => ipcRenderer.send("hud:minimize"),
  togglePin: () => ipcRenderer.send("hud:toggle-pin"),
  openInspector: () => ipcRenderer.send("hud:open-inspector"),
  openPath: (targetPath) => ipcRenderer.send("hud:open-path", targetPath),
  quit: () => ipcRenderer.send("hud:quit"),
  pushOverlay: (payload) => ipcRenderer.send("overlay:push", payload),
  onFocusInput: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:focus-input", fn);
    return () => ipcRenderer.removeListener("hud:focus-input", fn);
  },
  onEmergencyStop: (cb) => {
    const fn = (_e, data) => cb(data);
    ipcRenderer.on("hud:emergency-stop", fn);
    return () => ipcRenderer.removeListener("hud:emergency-stop", fn);
  },
  onPinChanged: (cb) => {
    const fn = (_e, pinned) => cb(Boolean(pinned));
    ipcRenderer.on("hud:pin-changed", fn);
    return () => ipcRenderer.removeListener("hud:pin-changed", fn);
  },
  onOverlayEvent: (cb) => {
    const fn = (_e, payload) => cb(payload);
    ipcRenderer.on("overlay:event", fn);
    return () => ipcRenderer.removeListener("overlay:event", fn);
  },
});
