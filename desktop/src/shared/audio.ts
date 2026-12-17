/**
 * Real-time audio capture (WebAudio AEC3 + energy VAD + 16kHz PCM16LE mono)
 * with zero-dependency RIFF WAV encoding for OpenAI-compatible STT endpoints
 * (`/v1/audio/transcriptions`) and interruptible local speech playback.
 */

export interface AudioPipelineCallbacks {
  onPcmChunk?: (chunk: ArrayBuffer) => void;
  onLevel?: (level: number, speaking: boolean) => void;
  /** Fired as soon as sustained speech onset is detected (for instant TTS mute / barge-in). */
  onSpeechStart?: () => void;
  /** Native input has already sent the PCM by the time the endpoint arrives. */
  onSpeechEnd?: () => void;
  /** Fired in continuous mode after each finished utterance without closing the microphone. */
  onUtterance?: (wav: Blob, durationMs: number) => void;
  /** Fired in one-shot mode when silence or maxDuration auto-stops recording. */
  onAutoStop?: (wav: Blob | null, durationMs: number) => void;
  onError?: (msg: string) => void;
}

export interface AudioCaptureOptions {
  /** Stream raw 16kHz PCM16 frames directly to server-side VAD/ASR without client WAV buffering. */
  streamOnly?: boolean;
  /** Keep microphone open across utterances and emit each phrase via `onUtterance`. */
  continuous?: boolean;
  /** Silence duration (ms) after speech before emitting an utterance in continuous mode. */
  utteranceSilenceMs?: number;
  /** Pre-roll audio kept before VAD speech onset so initial syllables are never clipped. */
  preRollMs?: number;
  /** Max length of a single utterance in continuous mode before force-flushing. */
  maxUtteranceMs?: number;
  /** Stop automatically after this many ms of silence following detected speech (one-shot mode). */
  autoStopSilenceMs?: number;
  /** Maximum recording length in ms before auto-stopping (one-shot mode). */
  maxDurationMs?: number;
}

const TARGET_SAMPLE_RATE = 16000;
const BASE_VAD_THRESHOLD = 0.026;
const MIN_SPEECH_MS = 140;
const MIN_VALID_AUDIO_MS = 300;

function resampleTo16kPcm16(input: Float32Array, srcRate: number, offset: number, previous: number): ArrayBuffer {
  if (srcRate === TARGET_SAMPLE_RATE) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out.buffer;
  }
  // Interpolate on one sample clock. Rounding the output length for each
  // 2048-sample block adds one extra sample every three blocks at 48 kHz.
  const first = Math.max(0, Math.floor((offset - 1) * TARGET_SAMPLE_RATE / srcRate) + 1);
  const end = Math.floor((offset + input.length - 1) * TARGET_SAMPLE_RATE / srcRate) + 1;
  const out = new Int16Array(end - first);
  for (let i = 0; i < out.length; i += 1) {
    const phase = (first + i) * srcRate - offset * TARGET_SAMPLE_RATE;
    const i0 = Math.floor(phase / TARGET_SAMPLE_RATE);
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = (phase - i0 * TARGET_SAMPLE_RATE) / TARGET_SAMPLE_RATE;
    const left = i0 < 0 ? previous : input[i0];
    const sample = left * (1 - frac) + input[i1] * frac;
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
  private preRollChunks: ArrayBuffer[] = [];
  private preRollBytes = 0;
  private maxPreRollBytes = Math.round(TARGET_SAMPLE_RATE * 2 * 0.35);
  private startedAt = 0;
  private utteranceStartedAt = 0;
  private speechMs = 0;
  private lastVoiceAt = 0;
  private hasSpoken = false;
  private inSpeech = false;
  private noiseFloor = 0.008;
  private streamOnly = false;
  private continuous = false;
  private utteranceSilenceMs = 550;
  private maxUtteranceMs = 15000;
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
    this.streamOnly = Boolean(opts?.streamOnly);
    this.continuous = Boolean(opts?.continuous);
    this.utteranceSilenceMs = opts?.utteranceSilenceMs ?? 550;
    this.maxUtteranceMs = opts?.maxUtteranceMs ?? 15000;
    const preRollMs = opts?.preRollMs ?? 350;
    this.maxPreRollBytes = Math.max(0, Math.round((TARGET_SAMPLE_RATE * 2 * preRollMs) / 1000));
    this.autoStopSilenceMs = opts?.autoStopSilenceMs ?? 1500;
    this.maxDurationMs = opts?.maxDurationMs ?? 30000;
    this.pcmChunks = [];
    this.totalBytes = 0;
    this.preRollChunks = [];
    this.preRollBytes = 0;
    this.speechMs = 0;
    this.hasSpoken = false;
    this.inSpeech = false;
    this.noiseFloor = 0.008;
    this.startedAt = performance.now();
    this.utteranceStartedAt = this.startedAt;
    this.lastVoiceAt = this.startedAt;

    const gen = ++this.generation;
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          // Disable AGC so WebRTC does not boost quiet room/background chatter during silence.
          autoGainControl: false,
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
      let sampleCount = 0;
      let previousSample = 0;
      for (const track of stream.getTracks()) {
        track.addEventListener("ended", () => {
          if (gen !== this.generation) return;
          this.stop();
          this.callbacks.onError?.("麦克风连接已中断，请重新开启。");
        }, { once: true });
      }

      this.processor.onaudioprocess = (ev) => {
        if (!this.running || gen !== this.generation) return;
        const input = ev.inputBuffer.getChannelData(0);
        if (!input.length) return;
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          sumSq += input[i] * input[i];
        }
        const rms = Math.sqrt(sumSq / Math.max(1, input.length));
        const onsetThresh = Math.max(BASE_VAD_THRESHOLD, this.noiseFloor * 2.4);
        const holdThresh = Math.max(BASE_VAD_THRESHOLD * 0.72, onsetThresh * 0.72);
        const speaking = this.inSpeech ? rms >= holdThresh : rms >= onsetThresh;
        // A busy renderer can deliver several chunks in a burst. A wall-clock
        // gap between callbacks must not turn a pause into a second command.
        const frameDurationMs = input.length * 1000 / srcRate;
        sampleCount += input.length;
        const now = this.startedAt + sampleCount * 1000 / srcRate;

        if (!this.inSpeech && rms < onsetThresh * 1.1) {
          this.noiseFloor = Math.max(0.004, Math.min(0.032, this.noiseFloor * 0.94 + rms * 0.06));
        }

        this.callbacks.onLevel?.(Math.min(1, rms * 10), speaking || this.inSpeech);
        const pcm = resampleTo16kPcm16(input, srcRate, sampleCount - input.length, previousSample);
        previousSample = input[input.length - 1];

        if (this.streamOnly) {
          // A local onset freezes dispatch while the ASR WebSocket is busy.
          // Only the recognizer can publish a transcript.
          if (speaking) {
            this.lastVoiceAt = now;
            this.speechMs += frameDurationMs;
            if (!this.inSpeech && this.speechMs >= MIN_SPEECH_MS) {
              this.inSpeech = true;
              this.callbacks.onSpeechStart?.();
            }
          } else {
            this.speechMs = 0;
            if (now - this.lastVoiceAt >= this.utteranceSilenceMs) this.inSpeech = false;
          }
          this.callbacks.onPcmChunk?.(pcm);
          return;
        }

        if (this.continuous) {
          if (!this.inSpeech) {
            this.preRollChunks.push(pcm);
            this.preRollBytes += pcm.byteLength;
            while (this.preRollBytes > this.maxPreRollBytes && this.preRollChunks.length > 1) {
              const dropped = this.preRollChunks.shift();
              if (dropped) this.preRollBytes -= dropped.byteLength;
            }
            if (speaking) {
              this.speechMs += frameDurationMs;
              this.lastVoiceAt = now;
              if (this.speechMs >= MIN_SPEECH_MS) {
                this.inSpeech = true;
                this.hasSpoken = true;
                this.utteranceStartedAt = now;
                this.pcmChunks = this.preRollChunks.slice();
                this.totalBytes = this.preRollBytes;
                this.preRollChunks = [];
                this.preRollBytes = 0;
                this.callbacks.onSpeechStart?.();
                for (const pre of this.pcmChunks) {
                  if (!this.running || gen !== this.generation) return;
                  this.callbacks.onPcmChunk?.(pre);
                }
                if (this.callbacks.onSpeechEnd) this.pcmChunks = [];
              }
            } else {
              // Reset transient clicks/noise bursts before reaching MIN_SPEECH_MS.
              this.speechMs = 0;
            }
            return;
          }

          // Currently inside an active spoken utterance.
          if (!this.callbacks.onSpeechEnd) this.pcmChunks.push(pcm);
          this.totalBytes += pcm.byteLength;
          if (this.callbacks.onSpeechEnd && this.totalBytes > TARGET_SAMPLE_RATE * 2 * 15) {
            this.stop();
            this.callbacks.onError?.("语音超过 15 秒，已停止。请分成较短的指令。");
            return;
          }
          this.callbacks.onPcmChunk?.(pcm);
          if (!this.running || gen !== this.generation) return;
          if (speaking) {
            this.lastVoiceAt = now;
          }
          const silentFor = now - this.lastVoiceAt;
          const uttElapsed = now - this.utteranceStartedAt;
          const hitSilence = this.utteranceSilenceMs > 0 && silentFor >= this.utteranceSilenceMs;
          const hitMax = this.maxUtteranceMs > 0 && uttElapsed >= this.maxUtteranceMs;
          if (hitSilence || hitMax) {
            const chunks = this.pcmChunks;
            const totalBytes = this.totalBytes;
            const durationMs = Math.round((totalBytes / (TARGET_SAMPLE_RATE * 2)) * 1000);
            this.pcmChunks = [];
            this.totalBytes = 0;
            this.inSpeech = false;
            this.speechMs = 0;
            if (this.callbacks.onSpeechEnd) {
              this.callbacks.onSpeechEnd();
            } else if (chunks.length > 0 && durationMs >= MIN_VALID_AUDIO_MS) {
              const wav = encodePcm16Wav(chunks, TARGET_SAMPLE_RATE);
              this.callbacks.onUtterance?.(wav, durationMs);
            }
          }
          return;
        }

        // Legacy one-shot capture mode.
        if (speaking) {
          this.speechMs += frameDurationMs;
          this.lastVoiceAt = now;
          if (!this.hasSpoken && this.speechMs >= MIN_SPEECH_MS) {
            this.hasSpoken = true;
            this.inSpeech = true;
            this.callbacks.onSpeechStart?.();
          }
        }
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
    const chunks = this.inSpeech || !this.continuous ? this.pcmChunks : [];
    const totalBytes = this.inSpeech || !this.continuous ? this.totalBytes : 0;
    const durationMs = Math.round((totalBytes / (TARGET_SAMPLE_RATE * 2)) * 1000);
    this.pcmChunks = [];
    this.totalBytes = 0;
    this.preRollChunks = [];
    this.preRollBytes = 0;
    this.inSpeech = false;
    this.stop();
    if (chunks.length === 0 || durationMs < MIN_VALID_AUDIO_MS) {
      return { wav: null, durationMs };
    }
    return { wav: encodePcm16Wav(chunks, TARGET_SAMPLE_RATE), durationMs };
  }

  stop(): void {
    this.generation += 1;
    this.running = false;
    this.pcmChunks = [];
    this.preRollChunks = [];
    this.totalBytes = this.preRollBytes = 0;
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
