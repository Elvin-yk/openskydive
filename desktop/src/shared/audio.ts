/**
 * Real-time audio capture (WebAudio AEC3 + energy VAD + 16kHz PCM16LE mono)
 * with zero-dependency RIFF WAV encoding for OpenAI-compatible STT endpoints
 * (`/v1/audio/transcriptions`) and interruptible local speech playback.
 */

export interface AudioPipelineCallbacks {
  onPcmChunk?: (chunk: ArrayBuffer) => void;
  onLevel?: (level: number, speaking: boolean) => void;
  onAutoStop?: (wav: Blob | null, durationMs: number) => void;
  onError?: (msg: string) => void;
}

export interface AudioCaptureOptions {
  /** Stop automatically after this many ms of silence following detected speech (0 = manual stop only). */
  autoStopSilenceMs?: number;
  /** Maximum recording length in ms before auto-stopping. */
  maxDurationMs?: number;
}

const TARGET_SAMPLE_RATE = 16000;
const VAD_THRESHOLD = 0.018;
const MIN_SPEECH_MS = 140;
const MIN_VALID_AUDIO_MS = 250;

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

export function encodePcm16Wav(chunks: ArrayBuffer[], sampleRate = TARGET_SAMPLE_RATE): Blob {
  let dataBytes = 0;
  for (const c of chunks) {
    dataBytes += c.byteLength;
  }
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i += 1) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate (16kHz * 1ch * 2B)
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  return new Blob([header, ...chunks], { type: "audio/wav" });
}

export class VoiceAudioPipeline {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private silentGain: GainNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private running = false;
  private generation = 0;
  private callbacks: AudioPipelineCallbacks;

  private pcmChunks: ArrayBuffer[] = [];
  private totalBytes = 0;
  private startedAt = 0;
  private speechMs = 0;
  private lastVoiceAt = 0;
  private hasSpoken = false;
  private autoStopSilenceMs = 1500;
  private maxDurationMs = 30000;

  constructor(callbacks: AudioPipelineCallbacks) {
    this.callbacks = callbacks;
  }

  get active(): boolean {
    return this.running;
  }

  async start(opts?: AudioCaptureOptions): Promise<void> {
    if (this.running) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.callbacks.onError?.("当前环境不支持麦克风录音。");
      return;
    }
    this.autoStopSilenceMs = opts?.autoStopSilenceMs ?? 1500;
    this.maxDurationMs = opts?.maxDurationMs ?? 30000;
    this.pcmChunks = [];
    this.totalBytes = 0;
    this.speechMs = 0;
    this.hasSpoken = false;
    this.startedAt = performance.now();
    this.lastVoiceAt = this.startedAt;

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
      this.silentGain = ctx.createGain();
      this.silentGain.gain.value = 0;

      const srcRate = ctx.sampleRate;
      const frameDurationMs = (2048 / Math.max(8000, srcRate)) * 1000;

      this.processor.onaudioprocess = (ev) => {
        if (!this.running || gen !== this.generation) return;
        const input = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          sumSq += input[i] * input[i];
        }
        const rms = Math.sqrt(sumSq / Math.max(1, input.length));
        const speaking = rms >= VAD_THRESHOLD;
        const now = performance.now();
        if (speaking) {
          this.speechMs += frameDurationMs;
          this.lastVoiceAt = now;
          if (this.speechMs >= MIN_SPEECH_MS) {
            this.hasSpoken = true;
          }
        }
        this.callbacks.onLevel?.(Math.min(1, rms * 10), speaking);
        const pcm = resampleTo16kPcm16(input, srcRate);
        this.pcmChunks.push(pcm);
        this.totalBytes += pcm.byteLength;
        this.callbacks.onPcmChunk?.(pcm);

        const elapsed = now - this.startedAt;
        const silentFor = now - this.lastVoiceAt;
        const hitSilence =
          this.autoStopSilenceMs > 0 && this.hasSpoken && silentFor >= this.autoStopSilenceMs;
        const hitMax = this.maxDurationMs > 0 && elapsed >= this.maxDurationMs;
        if (hitSilence || hitMax) {
          const { wav, durationMs } = this.stopAndExportWav();
          this.callbacks.onAutoStop?.(wav, durationMs);
        }
      };

      this.source.connect(this.processor);
      this.processor.connect(this.silentGain);
      this.silentGain.connect(ctx.destination);
      this.running = true;
    } catch (err) {
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
      }
      this.stop();
      this.callbacks.onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  stopAndExportWav(): { wav: Blob | null; durationMs: number } {
    const chunks = this.pcmChunks;
    const totalBytes = this.totalBytes;
    const durationMs = Math.round((totalBytes / (TARGET_SAMPLE_RATE * 2)) * 1000);
    this.pcmChunks = [];
    this.totalBytes = 0;
    this.stop();
    if (chunks.length === 0 || durationMs < MIN_VALID_AUDIO_MS) {
      return { wav: null, durationMs };
    }
    return { wav: encodePcm16Wav(chunks, TARGET_SAMPLE_RATE), durationMs };
  }

  stop(): void {
    this.generation += 1;
    this.running = false;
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
    this.callbacks.onLevel?.(0, false);
  }
}

export function speakNarration(text: string, enabled: boolean): void {
  if (!enabled || !text.trim() || typeof window.speechSynthesis === "undefined") return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.1;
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
