import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  cancelNarration, FILE_TRANSCRIPTION_SILENCE_MS, isLikelyVoiceNoiseWhenIdle, isVoiceStopCommand,
  shouldAutoSendSpokenDraft, speakNarration,
  VoiceAudioPipeline,
} from "../shared/audio";
import { localAsrError, resolveRecordedInput, voiceInput } from "../shared/connection";
import { holoFailure, holoSummary, useHoloWorker } from "../shared/holo";
import {
  DaemonClient, interruptible, plannerSummary, SpeechCapture, speechDisposition, validVoiceText,
  type SpeechOrigin, type StreamingAudioHandle,
} from "../shared/client";
import { t } from "../shared/i18n";
import { CloseIcon, HistoryIcon, MicIcon, PlayIcon, SendIcon, SettingsIcon, StopIcon } from "../shared/icons";
import { Orb } from "../shared/Orb";
import type {
  ClientSettings,
  ConfirmAlternative,
  ConfirmRequest,
  DaemonStatus,
  OverlayEventMessage,
  TimelineItem,
} from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:9998";
const DEFAULT_WS = "ws://127.0.0.1:9998/ws";

const COLLAPSED_W = 92;
const COLLAPSED_H = 92;
const EXPANDED_W = 420;
const TARGET_OPTIONS: { id: ConfirmAlternative; label: string }[] = [
  { id: "reobserve", label: t("Look again") },
  { id: "point", label: t("Mark only") },
  { id: "clarify", label: t("Add a name") },
];
const STATUS_TOAST_W = 300;
const STATUS_TOAST_H = 148;
// While a task runs, keep Stop on screen in a strip no taller than the orb.
const RUN_PILL_W = 288;
// Suggestions fill the input. The user still reviews and sends them.
const SUGGESTIONS = [t("Show me where to change the screen brightness"), t("Open the browser and search for tomorrow's weather"), t("Open a text editor and write a shopping list")];
const DEMO_SUGGESTIONS = ["Annotate the photo", "Write a note: hello", "Delete roadmap.md"];

function isLocalUrl(url: string): boolean {
  const low = (url || "").toLowerCase();
  return low.includes("127.0.0.1") || low.includes("localhost") || low.includes("::1");
}

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [pinned, setPinned] = useState(true);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [settings, setSettings] = useState<ClientSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [reviewText, setReviewText] = useState("");
  const reviewing = confirmReq?.category === "voice_text";
  const replacing = confirmReq?.category === "voice_replace";
  const [latestNotice, setLatestNotice] = useState<TimelineItem | null>(null);
  const [history, setHistory] = useState<TimelineItem[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  const [expanded, setExpanded] = useState(true);
  const [shareHud, setShareHud] = useState(false);
  const [demo, setDemo] = useState(false);
  const [daemonHttp, setDaemonHttp] = useState("");
  const [daemonToken, setDaemonToken] = useState("");
  const [input, setInput] = useState("");
  const [micOn, setMicOn] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [toastText, setToastText] = useState("");
  const [dispatchError, setDispatchError] = useState("");
  const showHolo = connected && expanded && settings?.holo_supported && settings.provider !== "codex" &&
    settings.grounder_base_url?.replace(/\/+$/, "") === "local://holo";
  const [holo] = useHoloWorker(showHolo ? daemonHttp : undefined, false, daemonToken);

  const clientRef = useRef<DaemonClient | null>(null);
  const audioRef = useRef<VoiceAudioPipeline | null>(null);
  const audioKindRef = useRef<"native" | "clip" | "transcribe">("transcribe");
  const inputController = useRef(new AbortController());
  const streamAsrRef = useRef<StreamingAudioHandle | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const draftValue = useRef(input);
  const reviewRef = useRef<HTMLTextAreaElement | null>(null);
  const voiceDraft = useRef(false);
  const draftQuestion = useRef<SpeechOrigin | null>(null);
  const [retry, setRetry] = useState<{ notice: string; session: string; task: string } | null>(null);
  const retrySpeech = retry && retry.notice === latestNotice?.id && retry.session === status?.session_id &&
    status.revision === 0 && status.task === retry.task ? retry.task : "";
  const selectOnEdit = useRef<{ text: string; range: [number, number] } | null>(null);
  const selectionReview = useRef<string | null>(null);
  const speech = useRef(new SpeechCapture());
  const daemonReviewSessionRef = useRef<string | null>(null);
  const pendingTypedTask = useRef("");
  const rejectRef = useRef<HTMLButtonElement | null>(null);
  const approveRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const settingsRef = useRef<ClientSettings | null>(null);
  const statusRef = useRef<DaemonStatus | null>(null);
  const expandedRef = useRef(false);
  const micOnRef = useRef(false);
  const sttQueueRef = useRef<Array<{ wav: Blob; origin: SpeechOrigin | null; sequence: number }>>([]);
  const sttBusyRef = useRef(false);
  const hudFocusRef = useRef({ expanded: false, confirm: false });
  hudFocusRef.current = { expanded, confirm: Boolean(confirmReq) };

  settingsRef.current = settings;
  draftValue.current = input;

  useLayoutEffect(() => {
    const pending = selectOnEdit.current;
    selectOnEdit.current = null;
    if (!pending || pending.text !== input || inputRef.current?.value !== input) return;
    // The controller sends code points. DOM selections use UTF-16 offsets.
    const [start, end] = pending.range;
    const chars = Array.from(input);
    if (end <= chars.length) {
      const offset = (i: number) => chars.slice(0, i).join("").length;
      inputRef.current.setSelectionRange(offset(start), offset(end));
    }
  }, [input]);
  statusRef.current = status;
  expandedRef.current = expanded;
  micOnRef.current = micOn;

  // Drag detection state for the floating orb.
  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startScreenX: number;
    startScreenY: number;
    lastScreenX: number;
    lastScreenY: number;
  }>({
    active: false,
    moved: false,
    startScreenX: 0,
    startScreenY: 0,
    lastScreenX: 0,
    lastScreenY: 0,
  });

  const showBriefToast = useCallback((msg: string, ms = 3200) => {
    setToastText(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastText("");
      toastTimerRef.current = null;
    }, ms);
  }, []);

  const syncWindowLayout = useCallback(() => {
    if (!window.skydiveShell?.setOrbLayout) return;
    const forceOpen = Boolean(confirmReq);
    if (expanded || forceOpen) {
      const popH = popoverRef.current ? Math.ceil(popoverRef.current.getBoundingClientRect().height) : 132;
      const totalH = Math.min(540, Math.max(168, popH + 104));
      window.skydiveShell.setOrbLayout({
        expanded: true,
        width: EXPANDED_W,
        height: totalH,
      });
      return;
    }
    if (micOn || transcribing || toastText) {
      window.skydiveShell.setOrbLayout({
        expanded: false,
        width: STATUS_TOAST_W,
        height: STATUS_TOAST_H,
      });
      return;
    }
    if (status?.active) {
      window.skydiveShell.setOrbLayout({ expanded: false, width: RUN_PILL_W, height: COLLAPSED_H });
      return;
    }
    window.skydiveShell.setOrbLayout({
      expanded: false,
      width: COLLAPSED_W,
      height: COLLAPSED_H,
    });
  }, [expanded, confirmReq, micOn, transcribing, toastText, status?.active]);

  useLayoutEffect(() => {
    syncWindowLayout();
  }, [syncWindowLayout, latestNotice, showHistory, voiceHint, status?.state, status?.step]);

  // Keep the active endpoint for an interruption even if cancellation
  // reaches the HUD before the recognizer returns the final.
  useEffect(() => {
    const origin = speech.current.origin;
    if (origin && origin.state !== "idle" && !status?.active) return;
    streamAsrRef.current?.setAgentActive(Boolean(status?.active));
  }, [status?.active]);

  useEffect(() => {
    if (!popoverRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      syncWindowLayout();
    });
    ro.observe(popoverRef.current);
    return () => ro.disconnect();
  }, [expanded, confirmReq, syncWindowLayout]);

  const handingOff = useRef(false);
  const invalidateCapture = useCallback(() => {
    inputController.current.abort();
    inputController.current = new AbortController();
    speech.current.clear(true);
    daemonReviewSessionRef.current = null;
    sttQueueRef.current.length = 0;
    const stream = streamAsrRef.current;
    streamAsrRef.current = null;
    stream?.close();
    audioRef.current?.stop();
    audioRef.current = null;
    audioKindRef.current = "transcribe";
    micOnRef.current = false;
    setMicOn(false);
    setTranscribing(false);
    setAudioLevel(0);
    setVoiceHint("");
  }, []);
  const stopAll = useCallback((reason: string) => {
    cancelNarration();
    invalidateCapture();
    clientRef.current?.stop(reason);
  }, [invalidateCapture]);
  const stopTaskKeepVoice = useCallback((reason: string) => {
    cancelNarration();
    sttQueueRef.current.length = 0;
    speech.current.clear(true);
    daemonReviewSessionRef.current = null;
    audioRef.current?.rearmStreamOnset();
    clientRef.current?.stop(reason, true);
  }, []);
  const beginSpeech = useCallback((source: "local" | "vad" = "local") => {
    const current = statusRef.current;
    if (!current || settingsRef.current?.connection?.mode !== "step") return;
    // A newer recording invalidates a pending upload. It may be the
    // second half of that instruction, even with no previous session.
    const overlap = source === "local" && sttBusyRef.current;
    if (speech.current.begin(current, source, overlap) && current.session_id) {
      if (!clientRef.current?.interruptForSpeech(current.session_id)) {
        stopAll("speech_interrupt_failed");
        setDispatchError(t("The interruption wasn't delivered. Check the desktop now."));
      }
    }
  }, [stopAll]);
  const withTargetFocus = useCallback(async (dispatch: () => void, review = false, skipIfUnfocused = false) => {
    if (handingOff.current) return;
    const signal = inputController.current.signal;
    setDispatchError("");
    handingOff.current = true;
    try {
      const unfocused = skipIfUnfocused && !hudFocusRef.current.expanded && !hudFocusRef.current.confirm && !document.hasFocus();
      if (!unfocused && statusRef.current?.runtime === "real" && window.skydiveShell?.yieldFocus) {
        setExpanded(false);
        setShowHistory(false);
        if (!await window.skydiveShell.yieldFocus(review)) {
          setExpanded(true);
          setDispatchError(t("Couldn't release keyboard focus. Try again."));
          return;
        }
      }
      if (!signal.aborted) dispatch();
    } catch {
      setExpanded(true);
      setDispatchError(t("Task not sent. Check the connection and the target window, then try again."));
    } finally {
      handingOff.current = false;
    }
  }, []);

  const approve = useCallback((id: string, hudClick = false, reviewed?: string) => {
    void withTargetFocus(() => {
      if (!clientRef.current?.resolveConfirmation(true, id, hudClick, undefined, reviewed)) {
        setDispatchError(t("Your confirmation wasn't delivered. Wait for the connection to return, then check the action again."));
      }
    }, reviewed !== undefined);
  }, [withTargetFocus]);

  const chooseTargetOption = (requestId: string, option: ConfirmAlternative, hudClick: boolean) => {
    const choose = () => {
      if (!clientRef.current?.resolveConfirmation(false, requestId, hudClick, option)) {
        setDispatchError(t("Your choice wasn't delivered. Check the connection and try again."));
      } else if (option === "clarify") {
        inputRef.current?.focus();
      }
    };
    if (option === "clarify") choose();
    else void withTargetFocus(choose);
  };

  const restoreSpeechDraft = () => {
    const current = statusRef.current;
    if (inputRef.current?.value || current?.active || !retrySpeech || !latestNotice) return;
    if (!retry || retry.notice !== latestNotice.id || retry.session !== current?.session_id ||
        current.revision !== 0 || current.task !== retrySpeech) return;
    const text = retrySpeech;
    const range = latestNotice.retryRange;
    selectOnEdit.current = range ? { text, range } : null;
    voiceDraft.current = true;
    draftQuestion.current = null;
    setInput(text);
    setRetry(null);
    inputRef.current?.focus();
  };

  const submitCommand = useCallback(
    (rawText?: string, source: "text" | "voice" = "text", utterance?: string) => {
      // Keep the voice callbacks and the socket effect stable while editing.
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      if (!text || !clientRef.current || !statusRef.current) return;
      if (rawText === undefined && voiceDraft.current) source = "voice";
      cancelNarration();
      const { active, session_id, revision: questionRevision } = statusRef.current;
      const stepVoice = source === "voice" && settingsRef.current?.connection?.mode === "step";
      if (stepVoice && rawText === undefined && draftQuestion.current &&
          speechDisposition(draftQuestion.current, statusRef.current) === "discard") {
        setDispatchError(t("The question has changed. Clear the old reply and give one complete instruction."));
        return;
      }
      const sequence = speech.current.sequence;
      if (stepVoice && active && statusRef.current.state !== "waiting_user") {
        setDispatchError(t("The previous task is still running. Stop it before sending a new voice instruction."));
        return;
      }
      const revision = settingsRef.current?.connection_revision;
      const signal = inputController.current.signal;
      const client = clientRef.current;
      void withTargetFocus(() => {
        const current = statusRef.current;
        if (clientRef.current !== client || (!utterance && (active !== current?.active || session_id !== current?.session_id)) ||
            (stepVoice && (sequence !== speech.current.sequence || (active &&
              (current?.state !== "waiting_user" || questionRevision === undefined || questionRevision !== current.revision)))) ||
            revision !== settingsRef.current?.connection_revision || signal.aborted) {
          setExpanded(true);
          setDispatchError(t("The task changed. Check your input and send it again."));
          return;
        }
        const guide = active && !utterance;
        const sent = guide ? client.sendGuidance(text, stepVoice && session_id ? session_id : undefined,
          stepVoice ? questionRevision : undefined)
          : client.startTask(text, source, utterance, stepVoice ? session_id : undefined);
        if (!sent) {
          setExpanded(true);
          setDispatchError(t("Connection lost, so nothing was sent. Try again once it returns."));
          return;
        }
        if (guide) showBriefToast(t("Extra instruction sent"), 1800);
        if (!guide) pendingTypedTask.current = rawText === undefined && source === "text" ? text : "";
        if (rawText === undefined && inputRef.current?.value.trim() === text) {
          voiceDraft.current = false;
          draftQuestion.current = null;
          speech.current.releaseReview();
          daemonReviewSessionRef.current = null;
          setInput("");
        }
      }, false, source === "voice" && rawText !== undefined);
    },
    [showBriefToast, withTargetFocus],
  );

  const dispatchSpokenText = useCallback(
    (rawText: string, utterance?: string, origin?: SpeechOrigin | null) => {
      const text = rawText.trim();
      if (!text || !clientRef.current) return;
      const hasDraft = voiceDraft.current || Boolean(draftValue.current.trim());
      const disposition = origin ? speechDisposition(origin, statusRef.current, hasDraft) : "send";
      if (disposition === "discard") {
        showBriefToast(t("The task changed, so the last transcript was ignored."));
        return;
      }
      if (isVoiceStopCommand(text)) {
        const stoppingTask = Boolean(statusRef.current?.active || (origin && origin.state !== "idle"));
        if (stoppingTask) {
          stopTaskKeepVoice("voice_stop");
          showBriefToast(t("🛑 Stopped by voice (“{text}”)", { text }), 2400);
        } else {
          cancelNarration();
          speech.current.releaseReview();
        }
        return;
      }
      if (!statusRef.current?.active && isLikelyVoiceNoiseWhenIdle(text)) {
        showBriefToast(t("Too short or repeated. No task was sent."), 2000);
        return;
      }
      const curSettings = settingsRef.current;
      const daemonReviewRequired = Boolean(
        daemonReviewSessionRef.current && daemonReviewSessionRef.current === statusRef.current?.session_id
      );
      const autoSend = shouldAutoSendSpokenDraft({
        disposition,
        autoSendEnabled: curSettings?.voice_auto_send !== false,
        hasDraft,
        originState: origin?.state,
        currentState: statusRef.current?.state,
        daemonReviewRequired,
      });
      if (autoSend) {
        speech.current.releaseReview();
        daemonReviewSessionRef.current = null;
        if (statusRef.current?.active) {
          showBriefToast(t("🎙 Interrupted: {text}", { text: text.slice(0, 30) }), 2600);
        } else {
          showBriefToast(`🎙 ${text.slice(0, 34)}`, 2600);
        }
        submitCommand(text, "voice", utterance);
      } else {
        // Manual submission of an A transcript still requires voice safeguards.
        voiceDraft.current = !utterance;
        draftQuestion.current = origin?.state === "waiting_user" ? origin : null;
        setInput(text);
        setExpanded(true);
        if (disposition === "draft") {
          setDispatchError(t("Transcript kept as a draft. Check the whole instruction, then press Enter to send."));
        }
        window.setTimeout(() => inputRef.current?.focus(), 60);
      }
    },
    [showBriefToast, stopTaskKeepVoice, submitCommand],
  );

  const processRecordedWav = useCallback(
    async (wav: Blob, origin: SpeechOrigin | null, sequence: number) => {
      if (!clientRef.current) return;
      const signal = inputController.current.signal;
      const curSettings = settingsRef.current;
      const target = statusRef.current?.active ? statusRef.current.session_id : null;
      setTranscribing(true);
      setVoiceHint(t("Transcribing…"));
      try {
        const res = await clientRef.current.transcribeAudio(wav, {
          signal,
          revision: curSettings?.connection_revision,
          language: curSettings?.voice_lang || "",
          model: curSettings?.effective_stt_model || curSettings?.stt_model || "whisper-1",
        });
        if (signal.aborted) return;
        if (sequence !== speech.current.sequence || (!origin &&
            target !== (statusRef.current?.active ? statusRef.current.session_id : null))) return;
        if (!res.ok) {
          const reason = res.status === 401 || res.status === 403 ? t("check the transcription key and its permissions")
            : res.status === 409 ? t("the connection changed, so please say it again")
            : res.status === 429 ? t("the transcription service is busy, so try again shortly") : t("check the transcription address and service");
          const errMsg = t("Speech recognition failed ({status}): {reason}.", { status: res.status, reason });
          setRetry(null);
          setLatestNotice({
            id: `stt-err-${Date.now()}`,
            kind: "error",
            text: errMsg,
            ts: Date.now(),
          });
          setExpanded(true);
          showBriefToast(errMsg, 4000);
          return;
        }
        const text = (res.text || "").trim();
        if (!text) {
          if (!micOnRef.current) {
            showBriefToast(t("No clear speech detected. Try again."), 2200);
          }
          return;
        }
        dispatchSpokenText(text, undefined, origin);
      } catch (err) {
        if (signal.aborted) return;
        const msg = err instanceof Error ? err.message : String(err);
        setLatestNotice({
          id: `stt-ex-${Date.now()}`,
          kind: "error",
          text: t("Speech recognition error: {msg}", { msg }),
          ts: Date.now(),
        });
        setExpanded(true);
      } finally {
        if (!signal.aborted) {
          setTranscribing(false);
          setVoiceHint(micOnRef.current ? t("Hands-free is on · Speak or interrupt at any time") : "");
          clientRef.current?.setVoiceState(micOnRef.current ? "listening" : "idle");
        }
      }
    },
    [showBriefToast, dispatchSpokenText],
  );

  const enqueueRecordedWav = useCallback(
    async (wav: Blob | null) => {
      const origin = speech.current.finish();
      if (!wav || (!origin && settingsRef.current?.connection?.mode === "step")) {
        if (!micOnRef.current) setVoiceHint("");
        return;
      }
      // Keep queue bounded so rapid follow-up/barge-in phrases never back up.
      if (sttQueueRef.current.length >= 2) {
        sttQueueRef.current.shift();
      }
      sttQueueRef.current.push({ wav, origin, sequence: speech.current.sequence });
      if (sttBusyRef.current) return;
      sttBusyRef.current = true;
      try {
        while (sttQueueRef.current.length > 0) {
          const next = sttQueueRef.current.shift();
          if (next && next.sequence === speech.current.sequence) {
            await processRecordedWav(next.wav, next.origin, next.sequence);
          }
        }
      } finally {
        sttBusyRef.current = false;
      }
    },
    [processRecordedWav],
  );

  const finishUtterance = useCallback(async (wav: Blob | null, kind: typeof audioKindRef.current) => {
    if (kind === "transcribe") return enqueueRecordedWav(wav);
    if (kind === "clip") {
      if (!wav) return;
      const client = clientRef.current;
      const revision = settingsRef.current?.connection_revision;
      if (!client || revision === undefined || statusRef.current?.active) {
        showBriefToast(t("Couldn't submit the recording. Check the connection and try again after the current task ends."));
        return;
      }
      if (wav.size > 44 + 16000 * 2 * 6) {
        invalidateCapture();
        client.setVoiceState("idle");
        showBriefToast(t("The recording passed 6 seconds, so the microphone is off. Try a shorter sentence."));
        return;
      }
      await withTargetFocus(() => {
        if (client !== clientRef.current || revision !== settingsRef.current?.connection_revision) return;
        const signal = inputController.current.signal;
        void client.startVoiceClip(wav, revision, signal).catch((err: Error) => {
          if (signal.aborted) return;
          setExpanded(true);
          setDispatchError(err.message);
        });
      });
      return;
    }
    clientRef.current?.endAudio();
    if (wav && !statusRef.current?.active) {
      submitCommand("Listen to the spoken instruction in the audio clip and act on the screenshot.", "voice");
    }
  }, [enqueueRecordedWav, invalidateCapture, showBriefToast, submitCommand, withTargetFocus]);

  const toggleVoice = useCallback(async () => {
    const continuous = settingsRef.current?.gateway_profile === "continuous" && !!settingsRef.current?.gateway_url;
    if (micOnRef.current) {
      if (continuous) {
        invalidateCapture();
        clientRef.current?.setVoiceState("idle");
        return;
      }
      const pipeline = audioRef.current;
      const streamAsr = streamAsrRef.current;
      audioRef.current = null;
      micOnRef.current = false;
      setMicOn(false);
      setAudioLevel(0);
      if (streamAsr) {
        pipeline?.stop();
        if (streamAsr.isOpen()) await streamAsr.flush();
        streamAsr.close();
        if (streamAsrRef.current !== streamAsr) return;
        streamAsrRef.current = null;
        speech.current.clear();
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
        return;
      }
      if (pipeline) {
        const { wav } = pipeline.stopAndExportWav();
        await finishUtterance(wav, audioKindRef.current);
        if (!wav || audioKindRef.current !== "transcribe") {
          setVoiceHint("");
          clientRef.current?.setVoiceState("idle");
        }
      } else {
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
      }
      return;
    }

    if (streamAsrRef.current || audioRef.current) return;
    if (!settingsRef.current || !statusRef.current) {
      showBriefToast(t("Loading connection settings. Turn on voice again when they are ready."), 3000);
      return;
    }
    cancelNarration();

    const capture = inputController.current.signal;
    const interruption = continuous ? undefined : {
      session: () => {
        const active = statusRef.current;
        return !capture.aborted && active && interruptible(active) ? active.session_id : null;
      },
      cancel: () => {
        cancelNarration();
        beginSpeech();
      },
    };
    const startClientVad = async (backend?: string) => {
      if (capture.aborted || audioRef.current) return;
      const input = resolveRecordedInput(settingsRef.current, backend);
      if (input === "off" || input === "unavailable") {
        setVoiceHint("");
        setDispatchError(input === "off" ? t("Input is set to keyboard only. Choose a voice input in Settings.") : t("Voice service unavailable. Check the voice input and service address."));
        setExpanded(true);
        return;
      }
      const native = input === "native";
      const transcribeFile = !continuous && input === "transcribe";
      audioKindRef.current = input;
      setVoiceHint(native ? t("Native voice · Audio goes to the realtime gateway") : input === "clip" ? t("Whole clips · Sent after each sentence, up to 6 seconds") : t("Transcribed after each sentence"));
      const pipeline = new VoiceAudioPipeline({
        interruption: transcribeFile ? interruption : undefined,
        onPcmChunk: native ? (chunk) => {
          if (!capture.aborted && !clientRef.current?.sendAudioChunk(chunk)) {
            stopAll("audio_backpressure");
            showBriefToast(t("The voice connection dropped or fell behind. Please say it again."), 3000);
          }
        } : undefined,
        onLevel: (lvl, speaking) => {
          setAudioLevel(lvl);
          if (speaking) cancelNarration();
        },
        onSpeechStart: () => {
          if (continuous && native && !capture.aborted) clientRef.current?.setVoiceState("speaking");
          if (transcribeFile && !capture.aborted) beginSpeech();
          cancelNarration();
          setVoiceHint(statusRef.current?.active ? t("🎙 Heard you, listening…") : t("🎙 Listening…"));
        },
        onSpeechResume: transcribeFile ? () => {
          const pending = speech.current.origin;
          const busy = Boolean(statusRef.current?.active) || voiceDraft.current || Boolean(draftValue.current.trim());
          if (pending && !capture.aborted && (pending.state !== "idle" || busy)) {
            pending.review = true;
          }
        } : undefined,
        onSpeechEnd: continuous && native ? () => {
          if (!capture.aborted) {
            clientRef.current?.endAudio();
            setVoiceHint(t("Streaming · Waiting for the model"));
          }
        } : undefined,
        onUtterance: (wav) => {
          if (!capture.aborted) void finishUtterance(wav, input);
        },
        onError: (msg) => {
          if (capture.aborted || audioRef.current !== pipeline) return;
          invalidateCapture();
          clientRef.current?.setVoiceState("idle");
          setLatestNotice({
            id: `mic-err-${Date.now()}`,
            kind: "error",
            text: t("Couldn't start the microphone: {msg}", { msg }),
            ts: Date.now(),
          });
          setExpanded(true);
        },
      });

      audioRef.current = pipeline;
      await pipeline.start({
        continuous: true,
        utteranceSilenceMs: transcribeFile ? FILE_TRANSCRIPTION_SILENCE_MS : undefined,
        preRollMs: 350,
        maxUtteranceMs: input === "clip" ? 6500 : 15000,
      });
      if (capture.aborted || audioRef.current !== pipeline) {
        pipeline.stop();
        return;
      }
      if (pipeline.active) {
        micOnRef.current = true;
        setMicOn(true);
        clientRef.current?.setVoiceState("listening");
      } else {
        audioRef.current = null;
        setVoiceHint("");
      }
    };

    const client = clientRef.current;
    if (!client) return;
    if (voiceInput(settingsRef.current) !== "probe") {
      await startClientVad();
      return;
    }
    setVoiceHint(t("Connecting to streaming speech…"));
    let utterance: string | undefined;
    let handle: StreamingAudioHandle | null = null;
    handle = client.openStreamingAudio({
      onReady: async () => {
        if (capture.aborted || audioRef.current) {
          handle?.close();
          return;
        }
        // Streaming ASR path: PCM goes to the streaming ASR socket only. The
        // gateway step model receives the final transcript; forwarding raw PCM to
        // /ws as well duplicated audio and triggered 6s pre-session buffering.
        const pipeline = new VoiceAudioPipeline({
          interruption,
          onPcmChunk: (chunk) => {
            if (!capture.aborted) handle?.sendPcm(chunk);
          },
          onSpeechStart: () => {
            if (capture.aborted) return;
            if (continuous) client.interruptForSpeech();
            else beginSpeech();
          },
          onLevel: (lvl) => setAudioLevel(lvl),
          onError: (msg) => {
            if (capture.aborted || audioRef.current !== pipeline) return;
            invalidateCapture();
            client.setVoiceState("idle");
            setLatestNotice({
              id: `mic-err-${Date.now()}`,
              kind: "error",
              text: t("Couldn't start the microphone: {msg}", { msg }),
              ts: Date.now(),
            });
            setExpanded(true);
          },
        });
        audioRef.current = pipeline;
        streamAsrRef.current = handle;
        await pipeline.start({ streamOnly: true });
        if (capture.aborted || audioRef.current !== pipeline) {
          pipeline.stop();
          handle?.close();
          return;
        }
        if (pipeline.active) {
          micOnRef.current = true;
          setMicOn(true);
          handle?.setAgentActive(Boolean(statusRef.current?.active));
          setVoiceHint(continuous ? t("Streaming · Live transcription") : t("Live transcription · Speak at any time to interrupt"));
          clientRef.current?.setVoiceState("listening");
        } else {
          handle?.close();
          streamAsrRef.current = null;
          audioRef.current = null;
          setVoiceHint("");
        }
      },
      onVad: (speaking) => {
        if (capture.aborted) return;
        if (continuous) {
          if (speaking) utterance = crypto.randomUUID();
          client.setVoiceState(speaking ? "speaking" : "listening", utterance);
        }
        if (speaking) {
          if (!continuous) beginSpeech("vad");
          cancelNarration();
          setToastText("");
          setVoiceHint(statusRef.current?.active ? t("🎙 Heard you, listening…") : t("🎙 Listening…"));
        } else {
          if (!continuous) {
            if (speech.current.origin) audioRef.current?.rearmStreamOnset();
            speech.current.end();
            handle?.setAgentActive(Boolean(statusRef.current?.active));
          }
          if (micOnRef.current) setVoiceHint(continuous ? t("Streaming · Live transcription") : t("Live transcription · Speak at any time to interrupt"));
        }
      },
      onPartial: (text) => {
        if (capture.aborted) return;
        const clean = text.trim();
        if (!clean) return;
        cancelNarration();
        setToastText("");
        setVoiceHint(`🎙 ${clean}…`);
        // Instant mid-utterance stop barge-in: no need to wait for trailing silence!
        if (statusRef.current?.active && isVoiceStopCommand(clean)) {
          stopTaskKeepVoice("voice_stop");
          showBriefToast(t("🛑 Stopped immediately (“{clean}”)", { clean }), 2200);
        }
      },
      onFinal: (text) => {
        if (capture.aborted) return;
        const clean = text.trim();
        if (micOnRef.current) {
          setVoiceHint(continuous ? t("Streaming · Live transcription") : t("Live transcription · Speak at any time to interrupt"));
        }
        const completed = utterance;
        utterance = undefined;
        const origin = speech.current.finish();
        if (!continuous && origin) audioRef.current?.rearmStreamOnset();
        if (!clean || (continuous && !completed)) return;
        if (settingsRef.current?.connection?.mode === "step" && !origin) return;
        dispatchSpokenText(clean, completed, origin);
      },
      onUnavailable: (reason, backend) => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
        }
        if (capture.aborted) return;
        if (reason.startsWith("local_asr_") && settingsRef.current?.local_asr?.enabled) {
          setVoiceHint("");
          setDispatchError(localAsrError(reason.slice("local_asr_".length)));
          setExpanded(true);
          return;
        }
        void startClientVad(backend);
      },
      onClose: (code) => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
          if (audioRef.current || code === "ambiguous_form" || code === "ambiguous_entry") {
            invalidateCapture();
            client.setVoiceState("idle");
            if (code === "ambiguous_entry") {
              setDispatchError(t("Couldn't make out the text for Notepad, so nothing ran. Turn on voice again and give one complete instruction."));
              setExpanded(true);
            } else if (code === "ambiguous_form") {
              setDispatchError(t("The form instruction contradicted itself, so nothing ran. Turn on voice again and give the full target and limits."));
              setExpanded(true);
            } else {
              showBriefToast(t("Streaming speech disconnected"), 2400);
            }
          }
        }
      },
    }, settingsRef.current?.connection_revision);
    streamAsrRef.current = handle;
  }, [beginSpeech, dispatchSpokenText, finishUtterance, invalidateCapture, showBriefToast, stopAll, stopTaskKeepVoice]);

  // Connect daemon + wire Electron shell events.
  useEffect(() => {
    let mounted = true;
    let client: DaemonClient | null = null;

    async function init() {
      const cfg = window.skydiveShell
        ? await window.skydiveShell.getConfig()
        : { daemonHttp: DEFAULT_HTTP, daemonWs: DEFAULT_WS, runMode: "real", platform: "web", alwaysOnTop: true, shareHud: false };
      if (!mounted) return;
      setPinned(Boolean(cfg.alwaysOnTop ?? true));
      setShareHud(Boolean(cfg.shareHud));
      setDemo(cfg.runMode === "demo");
      setDaemonHttp(cfg.daemonHttp.replace(/\/+$/, ""));
      setDaemonToken(cfg.daemonToken || "");

      client = new DaemonClient(cfg.daemonHttp, cfg.daemonWs, {
        onConnectionChange: (ok) => {
          setConnected(ok);
          if (!ok) {
            pendingTypedTask.current = "";
            selectionReview.current = null;
            setRetry(null);
            invalidateCapture();
            settingsRef.current = null;
            setSettings(null);
            statusRef.current = null;
            if (handingOff.current) {
              setExpanded(true);
              setDispatchError(t("Connection lost. Check the task again once it returns."));
            }
            setStatus(null);
            setConfirmReq(null);
          }
        },
        onVoiceStopped: () => {
          cancelNarration();
          invalidateCapture();
        },
        onHudDodge: ({ x, y }) => {
          window.skydiveShell?.dodgePoint?.(x, y);
        },
        onSnapshot: (st, cfgSettings) => {
          settingsRef.current = cfgSettings;
          statusRef.current = st;
          setStatus(st);
          setSettings(cfgSettings);
        },
        onSettings: (next) => {
          const previous = settingsRef.current;
          if (previous && previous.record_trajectory !== next.record_trajectory) {
            const text = next.record_trajectory ? (next.recording_active ? t("Recording this session on this computer") : t("Recording starts with the next task"))
              : t("Recording stopped");
            showBriefToast(text, 2500);
            setLatestNotice({ id: `recording-${Date.now()}`, text, kind: "recording", ts: Date.now() });
          }
          if (previous && (previous.connection_revision !== next.connection_revision ||
              previous.voice_input !== next.voice_input || previous.gateway_url !== next.gateway_url ||
              previous.gateway_profile !== next.gateway_profile ||
              previous.gateway_frame_width !== next.gateway_frame_width ||
              previous.effective_base_url !== next.effective_base_url ||
              previous.effective_model !== next.effective_model ||
              previous.effective_stt_base_url !== next.effective_stt_base_url ||
              previous.has_stt_api_key !== next.has_stt_api_key ||
              previous.stt_model !== next.stt_model)) {
            const wasListening = !!audioRef.current;
            invalidateCapture();
            if (wasListening) {
              client?.setVoiceState("idle");
              showBriefToast(t("The connection changed, so the microphone is off. Turn it on again when you need it."));
            }
          }
          settingsRef.current = next;
          setSettings(next);
          setStatus((prev) =>
            prev
              ? {
                  ...prev,
                  gateway_mode: Boolean(next.gateway_url),
                  gateway_url: next.gateway_url || "",
                  recording_active: next.recording_active,
                }
              : prev,
          );
        },
        onStatusPatch: (patch) => {
          if (statusRef.current) statusRef.current = { ...statusRef.current, ...patch };
          if (patch.state === "running" && patch.task) {
            selectionReview.current = null;
            setRetry(null);
            setLatestNotice(null);
            setDispatchError("");
          }
          if (patch.state === "idle" || (patch.task && patch.task !== pendingTypedTask.current)) {
            pendingTypedTask.current = "";
          }
          setStatus((prev) => (prev ? { ...prev, ...patch } : prev));
        },
        onConfirmRequest: (req) => {
          setConfirmReq(req);
          setReviewText(req?.category === "voice_text" ? req.voice_text ?? "" : "");
          if (req) {
            const current = statusRef.current;
            selectionReview.current = req.category === "voice_selection" && current?.revision === 0
              ? current.session_id : null;
            setLatestNotice(null);
            setDispatchError("");
            setToastText("");
            setShowHistory(false);
            setExpanded(true);
          }
        },
        onTimeline: (item) => {
          setHistory((prev) => [...prev.slice(-24), item]);
          const origin = statusRef.current;
          if (item.retrySession && (item.retrySession !== origin?.session_id || origin.revision !== 0)) return;
          if (
            item.kind === "done" ||
            item.kind === "safety" ||
            item.kind === "ask" ||
            item.kind === "error" ||
            item.kind === "message" ||
            item.kind === "action"
          ) {
            setLatestNotice(item);
          }
          if (item.kind === "ask") {
            setShowHistory(false);
            setExpanded(true);
          } else if (item.kind === "done" || item.kind === "safety") {
            const current = statusRef.current;
            if (item.code === "action_declined" && selectionReview.current &&
                selectionReview.current === current?.session_id && current.revision === 0 && current.task) {
              selectionReview.current = null;
              setRetry({ notice: item.id, session: current.session_id, task: current.task });
              setShowHistory(false);
              setExpanded(true);
              return;
            }
            showBriefToast(item.text.slice(0, 64), 4200);
          } else if (item.kind === "action" && item.ok === false) {
            showBriefToast(item.text.slice(0, 64), 4000);
          } else if (item.kind === "error") {
            const current = statusRef.current;
            if (item.retrySession && item.retrySession === current?.session_id &&
                current.revision === 0 && current.task) {
              if (micOnRef.current && settingsRef.current?.connection?.mode === "step") {
                speech.current.requireReview(item.retrySession);
                daemonReviewSessionRef.current = item.retrySession;
              }
              setRetry({ notice: item.id, session: item.retrySession, task: current.task });
              setShowHistory(false);
              setExpanded(true);
              return;
            }
            if (["dictation_incomplete", "dictation_destination", "dictation_ambiguous", "dictation_target",
                 "speech_fragment", "speech_target", "edit_needs_phrase"].includes(item.code ?? "")) {
              // The next final may contain just the missing value.
              if (["dictation_incomplete", "dictation_destination", "dictation_ambiguous",
                   "speech_fragment", "speech_target"].includes(item.code ?? "") &&
                  micOnRef.current && current?.session_id &&
                  settingsRef.current?.connection?.mode === "step") {
                speech.current.requireReview(current.session_id);
                daemonReviewSessionRef.current = current.session_id;
              }
              setRetry(null);
              setShowHistory(false);
              setExpanded(true);
              return;
            }
            if (item.code === "protected_document" || item.code === "protected_screen") {
              const retry = pendingTypedTask.current;
              if (retry) setInput((value) => value || retry);
              setShowHistory(false);
              setExpanded(true);
              setDispatchError(item.text);
              return;
            }
            showBriefToast(t("Error: {text}", { text: item.text.slice(0, 48) }), 4500);
          }
        },
        onOverlay: (overlayMsg: OverlayEventMessage) => {
          window.skydiveShell?.pushOverlay(overlayMsg);
        },
        onFrame: () => {
          // Floating orb does not subscribe to preview frames.
        },
        onSpokenMessage: (text) => {
          speakNarration(text, Boolean(settingsRef.current?.voice_tts));
        },
      }, cfg.daemonToken || "");
      clientRef.current = client;
      client.setWantFrames(false);
      client.connect();
    }

    init();

    const offFocus = window.skydiveShell?.onFocusInput(() => {
      setExpanded(true);
      // Let the existing keyboard shortcut reach an approval without a mouse takeover.
      window.setTimeout(() => (reviewRef.current ?? rejectRef.current ?? inputRef.current)?.focus(), 60);
    });
    const offToggleInput = window.skydiveShell?.onToggleInput(() => {
      setExpanded((prev) => {
        const next = !prev;
        if (next) {
          window.setTimeout(() => (reviewRef.current ?? inputRef.current)?.focus(), 60);
        } else {
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
        return next;
      });
    });
    const offToggleVoice = window.skydiveShell?.onToggleVoice(() => {
      void toggleVoice();
    });
    const offPauseResume = window.skydiveShell?.onTogglePauseResume(() => {
      if (!statusRef.current) return;
      void withTargetFocus(() => clientRef.current?.resume());
    });
    const offToggleRec = window.skydiveShell?.onToggleRecording(() => {
      const saved = settingsRef.current;
      if (!saved || !clientRef.current?.setRecording(!saved.record_trajectory)) {
        showBriefToast(t("Not connected to the local service. Recording is unchanged."), 3000);
      }
    });
    const offStop = window.skydiveShell?.onEmergencyStop((d) => {
      stopAll(d?.reason || "hotkey");
      showBriefToast(t("Task stopped"), 2000);
    });
    const offPin = window.skydiveShell?.onPinChanged((isPinned) => setPinned(isPinned));

    return () => {
      mounted = false;
      offFocus?.();
      offToggleInput?.();
      offToggleVoice?.();
      offPauseResume?.();
      offToggleRec?.();
      offStop?.();
      offPin?.();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      invalidateCapture();
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [invalidateCapture, showBriefToast, stopAll, toggleVoice, withTargetFocus]);

  // Keyboard shortcuts inside orb window: Esc collapses, double Esc stops, Y/N resolves confirm.
  useEffect(() => {
    let lastEsc = 0;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        const now = performance.now();
        if (lastEsc > 0 && now - lastEsc < 800 && !ev.repeat) {
          stopAll("esc_twice");
          lastEsc = 0;
          return;
        }
        lastEsc = now;
        if (expandedRef.current && !confirmReq) {
          setExpanded(false);
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
      } else if (confirmReq && confirmReq.category !== "voice_text" && !ev.repeat && !ev.isComposing && !ev.ctrlKey && !ev.metaKey && !ev.altKey && document.activeElement !== inputRef.current) {
        if (ev.key.toLowerCase() === "y") {
          if (confirmReq.category === "voice_replace" && document.activeElement !== rejectRef.current &&
              document.activeElement !== approveRef.current) return;
          approve(confirmReq.request_id);
        } else if (ev.key.toLowerCase() === "n") {
          clientRef.current?.resolveConfirmation(false, confirmReq.request_id);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmReq, approve, stopAll]);

  // Pointer drag vs click handling on the floating orb.
  const onOrbPointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startScreenX: e.screenX,
      startScreenY: e.screenY,
      lastScreenX: e.screenX,
      lastScreenY: e.screenY,
    };
  };

  const onOrbPointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    const totalDx = e.screenX - dragRef.current.startScreenX;
    const totalDy = e.screenY - dragRef.current.startScreenY;
    if (!dragRef.current.moved && Math.hypot(totalDx, totalDy) > 4) {
      dragRef.current.moved = true;
    }
    if (dragRef.current.moved) {
      const dx = e.screenX - dragRef.current.lastScreenX;
      const dy = e.screenY - dragRef.current.lastScreenY;
      dragRef.current.lastScreenX = e.screenX;
      dragRef.current.lastScreenY = e.screenY;
      if (dx !== 0 || dy !== 0) {
        window.skydiveShell?.moveOrbBy(dx, dy);
      }
    }
  };

  const onOrbPointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    dragRef.current.moved = false;
    if (wasMoved) return;

    // If currently recording in collapsed mode, clicking the orb stops & transcribes.
    if (micOn && !expanded) {
      void toggleVoice();
      return;
    }

    setExpanded((prev) => {
      const next = !prev;
      if (next) {
        window.setTimeout(() => (reviewRef.current ?? inputRef.current)?.focus(), 60);
      } else {
        setShowHistory(false);
        window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
      }
      return next;
    });
  };

  const onOrbContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    window.skydiveShell?.showOrbContextMenu({
      expanded,
      active: Boolean(status?.active),
      paused: status?.state === "paused",
      recording: Boolean(settings?.record_trajectory),
      micOn,
      pinned,
      runtime: status?.runtime || "real",
    });
  };

  const engineState = status?.state || "idle";
  const isGatewayMode = Boolean(status?.gateway_mode || settings?.gateway_url);
  const useCodex = !isGatewayMode && settings?.provider === "codex";
  const needsApiSetup =
    connected &&
    settings !== null &&
    !isGatewayMode && !useCodex &&
    !settings.has_api_key &&
    !isLocalUrl(settings.base_url || settings.effective_base_url || "");

  const orbMood = !connected
    ? "offline"
    : confirmReq
      ? "confirm"
      : micOn
        ? "listening"
        : transcribing
          ? "transcribing"
          : engineState === "paused"
            ? "paused"
            : status?.active
              ? "running"
              : "idle";

  const showCompactToast = !expanded && !confirmReq && Boolean(micOn || transcribing || toastText);
  const showRunPill = !expanded && !confirmReq && !showCompactToast && Boolean(status?.active);
  const pulseScale = micOn ? 1 + Math.min(0.32, audioLevel * 0.42) : 1;

  const gatewayHostLabel = (() => {
    const raw = status?.gateway_url || settings?.gateway_url || "";
    if (!raw) return "Gateway";
    try {
      const u = new URL(raw);
      return status?.route ? `Gateway · ${status.route}` : `Gateway · ${u.host}`;
    } catch {
      return status?.route ? `Gateway · ${status.route}` : "Gateway";
    }
  })();

  const surface = status?.runtime === "virtual" ? t("Virtual desktop") : status?.runtime === "browser" ? t("Isolated page") : t("Real desktop");
  const planner = demo ? t("Scripted demo") : settings?.vision_only ? t("Vision only") : settings?.local_fast_commands ? t("Hybrid") : t("Model");
  const pathSummary = plannerSummary(
    status?.planner, status?.first_proposal, status?.first_confidence, status?.first_action_count,
  );
  const gatewayModel = status?.gateway_model;
  const gatewayIdentity = `${gatewayModel?.id ?? ""} ${gatewayModel?.repository ?? ""} ${gatewayModel?.fp8_repository ?? ""} ${status?.route ?? ""}`;
  const qwen4Gateway = /qwen4/i.test(gatewayIdentity);
  const holo4Gateway = !qwen4Gateway && /holo4/i.test(gatewayIdentity);
  const gatewayReadiness = status?.gateway_readiness?.state === "ready" ? "ready"
    : status?.gateway_readiness?.state === "unavailable" ? "failed" : "";
  const gatewayReadinessLabel = gatewayReadiness === "ready" ? t("Ready")
    : gatewayReadiness === "failed" ? t("Unavailable") : t("Not verified");
  const recent = history.slice(-8);
  const stateLabel = !connected
    ? t("Connecting…")
    : reviewing
      ? t("Waiting for your review")
      : micOn
        ? t("Listening")
        : transcribing
          ? t("Transcribing")
          : engineState === "paused"
            ? t("Paused (you took over the mouse)")
            : engineState === "waiting_user"
              ? t("Waiting for your reply")
              : status?.active
                ? t("Running · Step {step}", { step: status.step || 1 })
                : isGatewayMode
                  ? gatewayHostLabel
                  : settings?.effective_model || settings?.model || (useCodex ? "Codex CLI" : t("Ready"));
  const resting = connected && !reviewing && !micOn && !transcribing && !status?.active &&
    engineState !== "paused" && engineState !== "waiting_user";
  const headline = confirmReq && !reviewing ? t("Needs your confirmation")
    : resting ? (needsApiSetup ? t("One step left: connect a model") : t("Ready when you are")) : stateLabel;
  // Keep recording, sharing and disabled safeguards first so truncation cannot hide them.
  const contextText = [
    connected && status?.recording_active && t("Recording"),
    shareHud && t("Visible when sharing"),
    connected && status?.policy === "off" && t("Safeguards off"),
    connected && status && surface,
    connected && status?.policy === "guide" && t("Guide only"),
    connected && status && planner,
    useCodex && settings?.codex_fast && t("Fast requested"),
    resting && !needsApiSetup && stateLabel,
  ].filter(Boolean).join(" · ");
  const showSuggestions = resting && !needsApiSetup && !confirmReq && !input && !dispatchError &&
    history.length === 0 && !latestNotice;
  const suggest = (text: string) => {
    voiceDraft.current = false;
    draftQuestion.current = null;
    setInput(text);
    inputRef.current?.focus();
  };
  const stopButton = (
    <button type="button" className="stop-btn" onClick={() => stopAll("user")} title={t("Stop the task (Ctrl/Cmd+Shift+X)")}>
      <StopIcon size={13} />{t("Stop")}
    </button>
  );

  return (
    <div className="orb-stage">
      {/* Compact floating toast when collapsed (voice listening / result feedback) */}
      {showCompactToast && (
        <div className={`mini-toast ${micOn ? "listening" : ""}`}>
          {micOn ? (
            <div className="mini-voice-row">
              <span className="voice-dot" />
              <span>{toastText || voiceHint || t("Hands-free is on…")}</span>
              <button
                type="button"
                className="mini-stop-mic"
                onClick={() => void toggleVoice()}
              >
                {t("Mute")}
              </button>
              {status?.active && stopButton}
            </div>
          ) : transcribing ? (
            <span>{t("Transcribing speech…")}</span>
          ) : (
            <div className="mini-voice-row">
              <span className="mini-toast-text">{toastText}</span>
              {status?.active && stopButton}
            </div>
          )}
        </div>
      )}

      {showRunPill && (
        <div className="run-pill" role="status">
          <span className="run-pill-text">{engineState === "paused" ? t("Paused") : stateLabel}</span>
          {engineState === "paused" && (
            <button type="button" className="round-btn" title={t("Resume the task")} aria-label={t("Resume the task")}
              onClick={() => { void withTargetFocus(() => clientRef.current?.resume()); }}>
              <PlayIcon size={14} />
            </button>
          )}
          {stopButton}
        </div>
      )}

      {/* Expanded Floating Input Bubble */}
      {(expanded || Boolean(confirmReq)) && (
        <div ref={popoverRef} className={confirmReq ? "orb-popover with-confirmation" : "orb-popover"}>
          <div className="pop-header">
            <span className="pop-status" title={shareHud ? t("{contextText} (tasks and confirmations may appear in recordings)", { contextText }) : contextText}>
              <strong>{headline}</strong>
              <small>{contextText}</small>
            </span>
            <span className="pop-spacer" />

            {showHolo && holo && holo.connection_revision === settings?.connection_revision && (
              <button className={`pop-pill holo ${holo.state}`} type="button"
                      title={holo.state === "failed" ? holoFailure(holo) : t("View local precise targeting and GPU memory use")}
                      onClick={() => window.skydiveShell?.openSettings()}>
                Holo {holoSummary(holo)}
              </button>
            )}
            {connected && qwen4Gateway && (
              <button className={`pop-pill holo ${gatewayReadiness}`} type="button"
                      title={t("Qwen4 gateway model · {id} · {gatewayReadinessLabel}{value}", { id: gatewayModel?.id || "Qwen4-35B-A3B", gatewayReadinessLabel, value: status?.gateway_readiness?.detail ? " · " + status.gateway_readiness.detail : "" })}
                      onClick={() => window.skydiveShell?.openSettings()}>
                Qwen4 · {gatewayReadinessLabel}
              </button>
            )}
            {connected && holo4Gateway && (
              <button className={`pop-pill holo ${gatewayReadiness}`} type="button"
                      title={t("Holo4 gateway model · {id} · {gatewayReadinessLabel}{value}", { id: gatewayModel?.id || "Holo4-35B-A3B", gatewayReadinessLabel, value: status?.gateway_readiness?.detail ? " · " + status.gateway_readiness.detail : "" })}
                      onClick={() => window.skydiveShell?.openSettings()}>
                Holo4 · {gatewayReadinessLabel}
              </button>
            )}
            {status && status.runtime !== "real" && window.skydiveShell && (
              <button className="pop-pill" type="button" onClick={() => window.skydiveShell?.openInspector()}
                      title={t("Open the local console to see the screen")}>{t("View")}</button>
            )}
            {status?.active && engineState === "paused" && (
              <button
                type="button"
                className="pop-pill resume"
                onClick={() => {
                  void withTargetFocus(() => clientRef.current?.resume());
                }}
              >
                <PlayIcon size={12} />{t("Resume")}
              </button>
            )}

            {status?.active && stopButton}

            {(recent.length > 0 || pathSummary) && (
              <button
                type="button"
                className={`pop-icon-btn ${showHistory ? "active" : ""}`}
                onClick={() => setShowHistory((v) => !v)}
                title={t("Show recent activity")}
                aria-expanded={showHistory}
              >
                <HistoryIcon size={16} />
              </button>
            )}

            <button
              type="button"
              className="pop-icon-btn"
              onClick={() => window.skydiveShell?.openSettings()}
              title={t("Open Settings")}
            >
              <SettingsIcon size={16} />
            </button>

            {!confirmReq && (
              <button
                type="button"
                className="pop-icon-btn"
                onClick={() => {
                  setExpanded(false);
                  setShowHistory(false);
                  window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
                }}
                title={t("Collapse (Esc)")}
              >
                <CloseIcon size={16} />
              </button>
            )}
          </div>

          {needsApiSetup && !reviewing && (
            <div className="setup-banner">
              <span>{t("Add an API key or connect a local model to get started.")}</span>
              <button
                type="button"
                className="setup-btn"
                onClick={() => (window.skydiveShell?.openWelcome ?? window.skydiveShell?.openSettings)?.()}
              >
                {t("Connect")}
              </button>
            </div>
          )}

          {confirmReq && (
            <div key={confirmReq.request_id} className={reviewing ? "confirm-box review" : "confirm-box"}>
              <div className="confirm-head">{reviewing ? t("Review the dictated text") : ["unverified_target", "visual_disagreement"].includes(confirmReq.category)
                ? t("Check where it will click") : confirmReq.category === "notepad_edit" ? t("Confirm the Notepad edit")
                  : confirmReq.category === "voice_selection" ? t("Check the item to select")
                  : replacing ? t("Confirm replacing all text in Notepad")
                    : confirmReq.category === "voice_enter" ? t("Confirm where to press Enter") : <>{t("Allow this step?")}<small>{confirmReq.category}</small></>}</div>
              <div className="confirm-desc">{reviewing && confirmReq.operation !== "field"
                ? confirmReq.operation === "replace" ? t("Replace everything in the current Notepad document")
                  : confirmReq.operation === "append" ? t("Append to the end of the current Notepad document") : t("Type in the current Notepad document")
                : confirmReq.describe}</div>
              {reviewing && (
                <>
                  <textarea ref={reviewRef} autoFocus className="review-value" rows={2} aria-label={t("Dictated text")} autoComplete="off" spellCheck={false}
                    value={reviewText} onChange={event => setReviewText(event.currentTarget.value)} />
                  <div className="review-tools" role="group" aria-label={t("Adjust capitalization")}>
                    <button type="button" onClick={() => setReviewText(reviewText.replace(/^[a-z]/, c => c.toUpperCase()))}>{t("Sentence case")}</button>
                    <button type="button" onClick={() => setReviewText(reviewText.replace(/(?:^| )[a-z]/g, c => c.toUpperCase()))}>{t("Title Case")}</button>
                    <button type="button" onClick={() => setReviewText(reviewText.replace(/[A-Z]/g, c => c.toLowerCase()))}>{t("lowercase")}</button>
                    <button type="button" disabled={!/[.。]$/.test(reviewText)}
                      onClick={() => setReviewText(reviewText.slice(0, -1))}>{t("Remove period")}</button>
                    <button type="button" onClick={() => setReviewText(confirmReq.voice_text ?? "")}>{t("Reset")}</button>
                  </div>
                </>
              )}
              <div className="confirm-reason">{reviewing
                ? !validVoiceText(reviewText) ? t("Enter 1 to 256 visible characters, without double quotes or spaces at either end.")
                  : confirmReq.operation === "replace" ? t("Check spelling, capitalization and punctuation. You will confirm once more before everything is replaced.")
                    : t("Check spelling, capitalization and punctuation. This exact text will be used.")
                : confirmReq.category === "unverified_target"
                ? t("The control you named couldn't be verified. Allow this only if the position is right.")
                : confirmReq.category === "visual_disagreement"
                  ? t("Holo suggested a position too far away, so it was discarded. Allow the click only if the original position is right.")
                  : confirmReq.reason}</div>
              {confirmReq.category === "unverified_target" && !!confirmReq.alternatives?.length &&
                <div className="confirm-btns alternatives">
                  {TARGET_OPTIONS.filter(({ id }) => confirmReq.alternatives?.includes(id)).map(({ id, label }) =>
                    <button key={id} type="button" className="cbtn deny"
                      onClick={event => chooseTargetOption(confirmReq.request_id, id, event.isTrusted && event.detail > 0)}>
                      {label}
                    </button>
                  )}
                </div>}
              {settings?.takeover_guard && !reviewing && (
                <div className="confirm-reason">
                  {t("Keep the mouse still after you allow this. You can also press Ctrl/Cmd+Shift+Space, check that Deny has focus, then press Y to allow or N to deny.")}
                </div>
              )}
              <div className="confirm-btns">
                <button
                  ref={rejectRef}
                  type="button"
                  className="cbtn deny"
                  onClick={() => clientRef.current?.resolveConfirmation(false, confirmReq.request_id)}
                >
                  {reviewing ? t("Cancel") : t("Deny (N)")}
                </button>
                <button
                  ref={approveRef}
                  type="button"
                  className="cbtn allow"
                  disabled={reviewing && !validVoiceText(reviewText)}
                  onClick={(event) => {
                    if (replacing && event.detail > 1) return;
                    approve(confirmReq.request_id, event.isTrusted && event.detail > 0, reviewing ? reviewText : undefined);
                  }}
                >
                  {reviewing ? t("Use this text") : replacing ? t("Replace all text (Y)") : t("Allow (Y)")}
                </button>
              </div>
            </div>
          )}

          {(micOn || transcribing) && (
            <div className="voice-bar">
              <span className={`voice-dot ${transcribing ? "spin" : ""}`} />
              <span className="voice-bar-text">{voiceHint || (transcribing ? t("Transcribing…") : t("Listening…"))}</span>
              {micOn && (
                <span className="voice-wave" aria-hidden="true">
                  {[0.5, 0.85, 1, 0.7, 0.45].map((weight, i) =>
                    <i key={i} style={{ transform: `scaleY(${(0.18 + Math.min(1, audioLevel * 1.5) * weight * 0.82).toFixed(3)})` }} />)}
                </span>
              )}
            </div>
          )}

          {dispatchError && <div className="notice-line error" role="alert">{dispatchError}</div>}
          {!showHistory && !reviewing && latestNotice && !dispatchError && (
            <div className={`notice-line ${latestNotice.ok === false ? "error" : latestNotice.kind}`}>
              <span className="notice-text">{latestNotice.text}</span>
              {retrySpeech && !input && !status?.active &&
                  (latestNotice.kind === "error" || latestNotice.code === "action_declined") && (
                <button type="button" className="retry-speech" onClick={() => restoreSpeechDraft()}>{t("Edit what I said · {retrySpeech}", { retrySpeech })}</button>
              )}
            </div>
          )}

          {showHistory && (recent.length > 0 || pathSummary) && (
            <div className="mini-history">
              {pathSummary && !recent.some(item => item.text === pathSummary) && (
                <div className="hist-item">
                  <span className="hist-tag">{t("path")}</span>
                  <span className="hist-text">{pathSummary}</span>
                </div>
              )}
              {recent.map((item) => (
                <div key={item.id} className={`hist-item ${item.kind}`}>
                  <span className="hist-tag">{item.kind}</span>
                  <span className="hist-text">{item.text}</span>
                </div>
              ))}
            </div>
          )}

          {showSuggestions && (
            <div className="suggestions">
              <p>{t("What should I do?")}</p>
              {(demo ? DEMO_SUGGESTIONS : SUGGESTIONS).map(text =>
                <button key={text} type="button" onClick={() => suggest(text)}>{text}</button>)}
            </div>
          )}

          <form
            className="input-pill"
            onSubmit={(e) => {
              e.preventDefault();
              if (!reviewing) submitCommand();
            }}
          >
            <input
              ref={inputRef}
              className="pill-input"
              value={input}
              onChange={(e) => {
                if (!e.target.value) {
                  if (voiceDraft.current) {
                    voiceDraft.current = false;
                    draftQuestion.current = null;
                    speech.current.releaseReview();
                    daemonReviewSessionRef.current = null;
                  }
                  setDispatchError("");
                }
                setInput(e.target.value);
              }}
              placeholder={
                reviewing ? t("Review the text above, or cancel")
                : engineState === "waiting_user"
                  ? t("Add the target's name or location…")
                  : status?.active
                    ? t("Add to or change the instruction…")
                    : t("Tell me what to do…")
              }
              disabled={!connected || reviewing}
            />
            <button
              type="button"
              className={`mic-btn ${micOn ? "recording" : ""} ${transcribing ? "busy" : ""}`}
              onClick={() => void toggleVoice()}
              disabled={!connected || (!micOn && voiceInput(settings) === "off")}
              title={micOn ? t("Turn off the microphone (Ctrl/Cmd+Shift+V)") : voiceInput(settings) === "off" ? t("Input is set to keyboard only") : t("Turn on voice input (Ctrl/Cmd+Shift+V)")}
            >
              <MicIcon size={17} />
            </button>
            <button
              type="submit"
              className="send-circle-btn"
              disabled={reviewing || !connected || !status || !input.trim()}
              title={t("Send")}
              aria-label={t("Send")}
            >
              <SendIcon size={17} />
            </button>
          </form>
        </div>
      )}

      {/* Floating Orb Anchor (fixed at bottom-right of transparent window) */}
      <div className="orb-anchor">
        {micOn && (
          <span
            className="orb-voice-ring"
            style={{ transform: `scale(${pulseScale.toFixed(3)})` }}
          />
        )}
        <button
          type="button"
          className={`orb-btn ${orbMood} ${expanded ? "is-open" : ""}`}
          onPointerDown={onOrbPointerDown}
          onPointerMove={onOrbPointerMove}
          onPointerUp={onOrbPointerUp}
          onContextMenu={onOrbContextMenu}
          title={t("Click to type · Drag to move · Right-click for the menu")}
          aria-label={`OpenSkydive · ${headline}`}
          aria-expanded={expanded}
        >
          <Orb mood={orbMood} size={58} level={micOn ? audioLevel : 0} />
          {status?.recording_active && <span className="orb-record-dot" aria-label={t("Recording this session on this computer")} />}
          {micOn && <span className="orb-core"><MicIcon size={21} /></span>}
          {needsApiSetup && !status?.active && <span className="orb-alert-dot" />}
        </button>
      </div>
    </div>
  );
}
