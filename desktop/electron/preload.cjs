"use strict";

const { contextBridge, ipcRenderer } = require("electron");

// The page picks its text while loading, so it needs the language first.
const { language, choice } = ipcRenderer.sendSync("skydive:language");

contextBridge.exposeInMainWorld("skydiveShell", {
  language,
  languageChoice: choice,
  setLanguage: (value) => ipcRenderer.invoke("settings:language", value),
  relaunch: () => ipcRenderer.send("settings:relaunch"),
  openKeyPage: (service) => ipcRenderer.send("skydive:open-key-page", service),
  openLog: () => ipcRenderer.send("skydive:open-log"),
  getConfig: () => ipcRenderer.invoke("skydive:config"),
  setOrbLayout: (layout) => ipcRenderer.send("hud:set-layout", layout),
  moveOrbBy: (dx, dy) => ipcRenderer.send("hud:move-by", { dx, dy }),
  dodgePoint: (x, y) => ipcRenderer.send("hud:dodge-point", { x, y }),
  showOrbContextMenu: (state) => ipcRenderer.send("hud:context-menu", state),
  setPolicyMenu: (menu) => ipcRenderer.send("hud:policy-menu", menu),
  onSetPolicy: (cb) => {
    const fn = (_e, policy) => cb(String(policy));
    ipcRenderer.on("hud:set-policy", fn);
    return () => ipcRenderer.removeListener("hud:set-policy", fn);
  },
  openSettings: () => ipcRenderer.send("settings:open"),
  openWelcome: () => ipcRenderer.send("welcome:open"),
  welcome: {
    access: () => ipcRenderer.invoke("welcome:access"),
    requestAccess: (kind) => ipcRenderer.invoke("welcome:request-access", kind),
    startDemo: () => ipcRenderer.send("welcome:start-demo"),
    relaunch: () => ipcRenderer.send("welcome:relaunch"),
    finish: (openInput) => ipcRenderer.send("welcome:finish", openInput === true),
  },
  closeSettings: () => ipcRenderer.send("settings:close"),
  setSettingsUnsaved: (unsaved) => ipcRenderer.send("settings:unsaved", unsaved === true),
  onConfirmCloseSettings: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("settings:confirm-close", fn);
    return () => ipcRenderer.removeListener("settings:confirm-close", fn);
  },
  minimizeSettings: () => ipcRenderer.send("settings:minimize"),
  minimizeHud: () => ipcRenderer.send("hud:minimize"),
  releaseFocus: () => ipcRenderer.send("hud:release-focus"),
  setKeyboardApproval: (id, shortcuts) => ipcRenderer.send("hud:keyboard-approval", id, shortcuts),
  editApproval: (id) => ipcRenderer.send("hud:edit-approval", id),
  onApprovalShortcut: (cb) => {
    const fn = (_e, id, action) => cb(id, action);
    ipcRenderer.on("hud:approval-shortcut", fn);
    return () => ipcRenderer.removeListener("hud:approval-shortcut", fn);
  },
  yieldFocus: (review = false, approvalId) => ipcRenderer.invoke("hud:yield-focus", review === true, approvalId),
  togglePin: () => ipcRenderer.send("hud:toggle-pin"),
  openInspector: () => ipcRenderer.send("hud:open-inspector"),
  quit: () => ipcRenderer.send("hud:quit"),
  pushOverlay: (payload) => ipcRenderer.send("overlay:push", payload),
  setOverlayInteractive: (interactive) => ipcRenderer.send("overlay:interactive", interactive),
  setOverlayAnswers: (visible) => ipcRenderer.send("overlay:answers", visible),
  editDrawing: (edit) => ipcRenderer.send("overlay:edit", edit),
  onDrawingEdit: (cb) => {
    const fn = (_e, edit) => cb(edit);
    ipcRenderer.on("hud:edit-drawing", fn);
    return () => ipcRenderer.removeListener("hud:edit-drawing", fn);
  },
  onFocusInput: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:focus-input", fn);
    return () => ipcRenderer.removeListener("hud:focus-input", fn);
  },
  onToggleInput: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-input", fn);
    return () => ipcRenderer.removeListener("hud:toggle-input", fn);
  },
  onToggleVoice: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-voice", fn);
    return () => ipcRenderer.removeListener("hud:toggle-voice", fn);
  },
  onTogglePauseResume: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-pause-resume", fn);
    return () => ipcRenderer.removeListener("hud:toggle-pause-resume", fn);
  },
  onToggleRecording: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:toggle-recording", fn);
    return () => ipcRenderer.removeListener("hud:toggle-recording", fn);
  },
  onEmergencyStop: (cb) => {
    const fn = (_e, data) => cb(data);
    ipcRenderer.on("hud:emergency-stop", fn);
    return () => ipcRenderer.removeListener("hud:emergency-stop", fn);
  },
  onClearDrawings: (cb) => {
    const fn = () => cb();
    ipcRenderer.on("hud:clear-drawings", fn);
    return () => ipcRenderer.removeListener("hud:clear-drawings", fn);
  },
  onSharingChanged: (cb) => {
    const fn = (_e, visible) => cb(Boolean(visible));
    ipcRenderer.on("skydive:sharing", fn);
    return () => ipcRenderer.removeListener("skydive:sharing", fn);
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
