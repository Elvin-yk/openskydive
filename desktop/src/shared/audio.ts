/**
 * Real-time audio capture (WebAudio AEC3 + energy VAD + 16kHz PCM16LE mono)
 * and interruptible local speech playback (inspired by MOSS-VL realtime-demo).
 */

export interface AudioPipelineCallbacks {
  onPcmChunk: (chunk: ArrayBuffer) => void;
  onLevel: (level: number, speaking: boolean) => void;
  onTranscript?: (text: string, isFinal: boolean) => void;
  onError?: (msg: string) => void;
}

const TARGET_SAMPLE_RATE = 16000;
const VAD_THRESHOLD = 0.022;
const FATAL_SR_ERRORS = new Set(["not-allowed", "service-not-allowed", "network", "audio-capture"]);

function resampleTo16kPcm16(input: Float32Array, srcRate: number): ArrayBuffer {
  if (srcRate === TARGET_SAMPLE_RATE) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out.buffer;
  }
  const ratio = srcRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    // Simple box-filter averaging reduces aliasing during downsampling.
    let acc = 0;
    for (let j = start; j < end; j += 1) {
      acc += input[j];
    }
    const sample = acc / Math.max(1, end - start);
    const clamped = Math.max(-1, Math.min(1, sample));
    out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }
  return out.buffer;
}

export class VoiceAudioPipeline {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private recognition: any = null;
  private running = false;
  private generation = 0;
  private callbacks: AudioPipelineCallbacks;

  constructor(callbacks: AudioPipelineCallbacks) {
    this.callbacks = callbacks;
  }

  get active(): boolean {
    return this.running;
  }

  async start(lang = ""): Promise<void> {
    if (this.running) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.callbacks.onError?.("Microphone capture is unavailable in this environment.");
      return;
    }
    const gen = ++this.generation;
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      // If stop() or another start() happened while getUserMedia was pending, release immediately.
      if (gen !== this.generation) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      const ctx = new AudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (gen !== this.generation) {
        stream.getTracks().forEach((t) => t.stop());
        ctx.close().catch(() => undefined);
        return;
      }

      this.stream = stream;
      this.ctx = ctx;
      this.source = ctx.createMediaStreamSource(stream);
      this.processor = ctx.createScriptProcessor(2048, 1, 1);
      // Route through a zero-gain node so Chromium pumps audio events without echoing mic to speakers.
      this.silentGain = ctx.createGain();
      this.silentGain.gain.value = 0;

      const srcRate = ctx.sampleRate;
      this.processor.onaudioprocess = (ev) => {
        if (!this.running || gen !== this.generation) return;
        const input = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          sumSq += input[i] * input[i];
        }
        const rms = Math.sqrt(sumSq / Math.max(1, input.length));
        const speaking = rms >= VAD_THRESHOLD;
        this.callbacks.onLevel(Math.min(1, rms * 9), speaking);
        const pcm = resampleTo16kPcm16(input, srcRate);
        this.callbacks.onPcmChunk(pcm);
      };

      this.source.connect(this.processor);
      this.processor.connect(this.silentGain);
      this.silentGain.connect(ctx.destination);
      this.running = true;
      this.startSpeechRecognition(lang, gen);
    } catch (err) {
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      this.stop();
      this.callbacks.onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  private startSpeechRecognition(lang: string, gen: number): void {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) return;
    try {
      const rec = new SR();
      rec.continuous = true;
      rec.interimResults = true;
      if (lang) rec.lang = lang;
      let fatal = false;
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onresult = (event: any) => {
        if (!this.running || gen !== this.generation) return;
        for (let i = event.resultIndex; i < event.results.length; i += 1) {
          const res = event.results[i];
          const text = String(res[0]?.transcript || "").trim();
          if (text) {
            this.callbacks.onTranscript?.(text, Boolean(res.isFinal));
          }
        }
      };
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      rec.onerror = (event: any) => {
        const code = String(event?.error || "");
        if (FATAL_SR_ERRORS.has(code)) {
          fatal = true;
        }
      };
      rec.onend = () => {
        if (!fatal && this.running && gen === this.generation && this.recognition === rec) {
          window.setTimeout(() => {
            if (!fatal && this.running && gen === this.generation && this.recognition === rec) {
              try {
                rec.start();
              } catch {
                // ignore restart race
              }
            }
          }, 400);
        }
      };
      rec.start();
      this.recognition = rec;
    } catch {
      this.recognition = null;
    }
  }

  stop(): void {
    this.generation += 1;
    this.running = false;
    if (this.recognition) {
      try {
        this.recognition.onend = null;
        this.recognition.stop();
      } catch {
        // ignore
      }
      this.recognition = null;
    }
    if (this.processor) {
      try {
        this.processor.disconnect();
      } catch {
        // ignore
      }
      this.processor = null;
    }
    if (this.silentGain) {
      try {
        this.silentGain.disconnect();
      } catch {
        // ignore
      }
      this.silentGain = null;
    }
    if (this.source) {
      try {
        this.source.disconnect();
      } catch {
        // ignore
      }
      this.source = null;
    }
    if (this.ctx) {
      this.ctx.close().catch(() => undefined);
      this.ctx = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.callbacks.onLevel(0, false);
  }
}

export function speakNarration(text: string, enabled: boolean): void {
  if (!enabled || !text.trim() || typeof window.speechSynthesis === "undefined") return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.12;
    window.speechSynthesis.speak(utter);
  } catch {
    // ignore speech errors
  }
}

export function cancelNarration(): void {
  if (typeof window.speechSynthesis === "undefined") return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // ignore
  }
}
