// Installed only in a fresh, loopback-only headless test context.
(() => {
  const rig = window.rig = {
    sockets: [], sent: [], events: [], actions: [], interrupts: [], callbackAcks: [], mediaRequests: 0, stopped: 0,
    disconnect: () => Promise.all(rig.sockets.map(socket => new Promise(resolve => {
      if (socket.readyState === WebSocket.CLOSED) return resolve();
      socket.addEventListener("close", resolve, { once: true });
      socket.close();
    }))),
    feed(level, frames) {
      const data = new Float32Array(2048).fill(level);
      for (let i = 0; i < frames; i++) {
        rig.callbackStart = performance.now();
        rig.processor.onaudioprocess({ inputBuffer: { getChannelData: () => data } });
      }
    },
  };
  const noop = () => () => {};
  const daemonWs = location.origin.replace(/^http/, "ws") + "/ws";
  window.skydiveShell = {
    getConfig: async () => ({
      daemonHttp: location.origin, daemonWs, runMode: "demo", platform: "web", alwaysOnTop: true, shareHud: false,
    }),
    onFocusInput: noop, onToggleInput: noop, onTogglePauseResume: noop,
    onToggleRecording: callback => { rig.toggleRecording = callback; return noop(); },
    onToggleVoice: callback => { rig.toggle = callback; return noop(); },
    onEmergencyStop: callback => { rig.stop = callback; return noop(); },
    onPinChanged: noop, setOrbLayout: noop, releaseFocus: noop, pushOverlay: noop,
  };
  Object.defineProperty(navigator, "mediaDevices", { value: {
    async getUserMedia() {
      rig.mediaRequests++;
      if (rig.deny) throw new DOMException("Fixture denied microphone access", "NotAllowedError");
      const track = { stop: () => rig.stopped++, addEventListener: noop };
      return { getTracks: () => [track] };
    },
  } });
  const node = () => ({ gain: {}, connect() {}, disconnect() {} });
  window.AudioContext = class {
    sampleRate = 48000;
    createMediaStreamSource = node;
    createGain = node;
    createScriptProcessor() { return rig.processor = node(); }
    async close() {}
  };
  // Observe production messages. Never synthesize a daemon reply.
  window.WebSocket = class extends WebSocket {
    constructor(url, ...args) {
      if (![daemonWs, daemonWs + "/audio"].includes(String(url).split("?")[0])) {
        throw new Error("Unexpected socket destination");
      }
      super(url, ...args);
      rig.sockets.push(this);
      this.addEventListener("message", event => {
        if (typeof event.data !== "string") return;
        const incoming = JSON.parse(event.data).event;
        if (!incoming) return;
        rig.events.push(incoming.type);
        if (incoming.type === "action") rig.actions.push(incoming.data.action.type);
        if (incoming.type === "stop_requested" && incoming.data.reason === "speech_onset") {
          const now = performance.now();
          rig.interrupts.push(now - rig.onset);
          rig.callbackAcks.push(now - rig.detectingCallback);
        }
      });
    }
    send(data) {
      if (typeof data === "string") {
        const msg = JSON.parse(data);
        if (msg.type === "speech_interrupt") {
          rig.detectingCallback = rig.callbackStart;
          rig.onset = performance.now();
        }
        if (["task", "confirm", "message", "speech_interrupt"].includes(msg.type)) rig.sent.push(msg.type);
      }
      super.send(data);
    }
  };
})();
