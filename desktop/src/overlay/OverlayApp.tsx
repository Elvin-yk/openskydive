import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { t } from "../shared/i18n";
import { arrangeAnswers, attachControls, type Drawing } from "./interaction";
import type { OverlayEventMessage } from "../shared/types";
import {
  activeSnapshotItems,
  legacyVisualFromAnnotation,
  legacyVisualFromAutoOverlay,
  legacyVisualFromOverlayAction,
  normalizeEpochMs,
  normalizeSnapshot,
  OverlayPaintSequence,
  renderSnapshot,
  type LegacyVisual,
} from "../shared/overlayScene";

interface Answer {
  id: string;
  text: string;
}

export function OverlayApp() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const answersRef = useRef<HTMLDivElement>(null);
  const controlsRef = useRef<ReturnType<typeof attachControls> | null>(null);
  const [hovered, setHovered] = useState<Drawing>();
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [raised, setRaised] = useState<string>();
  const [idle, setIdle] = useState(false);
  const legacyRef = useRef<LegacyVisual[]>([]);
  const fallbackRef = useRef<LegacyVisual[]>([]);
  const snapshotSeenRef = useRef(false);
  const screenRef = useRef<[number, number]>([window.innerWidth, window.innerHeight]);
  const seqRef = useRef(0);

  useLayoutEffect(() => {
    window.skydiveShell?.setOverlayAnswers?.(answers.length > 0);
  }, [answers]);

  useLayoutEffect(() => {
    if (!idle || !answers.length) return;
    const fit = () => arrangeAnswers(answersRef.current!, controlsRef.current?.drawings ?? []);
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [idle, answers]);

  useEffect(() => {
    let raf = 0;
    let expiryTimer: number | null = null;
    const paint = new OverlayPaintSequence();
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

    const clearExpiry = () => {
      if (expiryTimer !== null) {
        window.clearTimeout(expiryTimer);
        expiryTimer = null;
      }
    };

    const scheduleRender = () => {
      if (!raf) raf = requestAnimationFrame(render);
    };

    const controls = attachControls(canvasRef.current!, scheduleRender, setHovered);
    controlsRef.current = controls;

    const render = () => {
      raf = 0;
      clearExpiry();
      const canvas = canvasRef.current;
      const now = Date.now();
      legacyRef.current = legacyRef.current.filter((v) => v.expiresAtMs > now);
      fallbackRef.current = fallbackRef.current.filter((v) => v.expiresAtMs > now);
      const active = activeSnapshotItems(paint.snapshot, now);
      if (paint.snapshot && !active.length) paint.update(null, undefined, now);
      const snapshot = paint.frame(now, reducedMotion.matches || active.length !== paint.snapshot?.items.length);
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const w = window.innerWidth;
        const h = window.innerHeight;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const legacy = [...legacyRef.current, ...fallbackRef.current];
          const style = snapshot?.render_style === "classic" ? "classic" : undefined;
          renderSnapshot(ctx, snapshot, w, h, now, { clear: true, legacy, style, drag: controls.preview });
        }
      }
      // A prefix needs another frame. A complete static scene only needs its expiry timer.
      if (snapshot !== paint.snapshot || legacyRef.current.length > 0 || fallbackRef.current.length > 0) {
        raf = requestAnimationFrame(render);
      } else if (active.length > 0) {
        let nextExpiry = Infinity;
        for (const item of active) {
          const exp = normalizeEpochMs(item.expires_at_epoch);
          if (exp !== null && exp > now && exp < nextExpiry) nextExpiry = exp;
        }
        if (Number.isFinite(nextExpiry)) {
          const delay = Math.min(2_147_483_647, Math.max(16, Math.ceil(nextExpiry - now + 16)));
          expiryTimer = window.setTimeout(scheduleRender, delay);
        }
      }
    };

    const off = window.skydiveShell?.onOverlayEvent((msg: OverlayEventMessage) => {
      const now = Date.now();
      if (Array.isArray(msg.screen) && msg.screen.length === 2) {
        const w = Number(msg.screen[0]);
        const h = Number(msg.screen[1]);
        if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
          screenRef.current = [w, h];
        }
      }
      if (msg.kind === "state") {
        controls.idle(msg.state === "idle");
        setIdle(msg.state === "idle");
        return;
      }
      if (msg.kind === "pointer" && typeof msg.x === "number" && typeof msg.y === "number") {
        controls.pointer(msg.x, msg.y);
        return;
      }
      if (msg.kind === "answer" && msg.id && msg.text) {
        const answer = { id: msg.id, text: msg.text };
        setAnswers(prev => [...prev, answer]);
        setRaised(msg.id);
        return;
      }
      if (msg.kind === "answer_clear") {
        controls.reset();
        setAnswers(prev => msg.all ? [] : prev.slice(0, -1));
        return;
      }
      if (msg.kind === "clear") {
        // A finished drawing comes with the message and stays.
        paint.update(normalizeSnapshot(msg.snapshot), undefined, now);
        controls.scene(paint.snapshot);
        legacyRef.current = [];
        fallbackRef.current = [];
        scheduleRender();
        return;
      }
      if (msg.kind === "overlay_snapshot") {
        const normalized = normalizeSnapshot(msg.snapshot);
        if (!normalized) return;
        snapshotSeenRef.current = true;
        screenRef.current = normalized.screen;
        fallbackRef.current = [];
        paint.update(normalized, msg.step, now);
        controls.scene(normalized);
        scheduleRender();
        return;
      }
      if (msg.kind === "overlay_action") {
        // The snapshot event is authoritative. Only synthesize a fallback for
        // daemons that have not emitted any overlay_snapshot yet.
        if (snapshotSeenRef.current) return;
        const visual = legacyVisualFromOverlayAction(
          msg as unknown as Record<string, unknown>,
          screenRef.current[0],
          screenRef.current[1],
          now,
        );
        if (visual) {
          fallbackRef.current.push({ ...visual, id: `fallback-${(seqRef.current += 1)}` });
          scheduleRender();
        }
        return;
      }
      if (msg.kind === "auto_overlay" && msg.item) {
        legacyRef.current.push({
          ...legacyVisualFromAutoOverlay(
            msg.item as unknown as Record<string, unknown>,
            screenRef.current[0],
            screenRef.current[1],
            now,
          ),
          id: `ao-${now}-${(seqRef.current += 1)}`,
        });
        scheduleRender();
        return;
      }
      if (msg.kind === "annotation" && msg.annotation) {
        const ann = msg.annotation;
        const ttl = Math.max(500, Number(ann.ttl_ms || 4000));
        const expiresAtMs = normalizeEpochMs(msg.expires_at) ?? now + ttl;
        legacyRef.current.push({
          ...legacyVisualFromAnnotation(ann, screenRef.current[0], screenRef.current[1], {
            id: `ann-${now}-${(seqRef.current += 1)}`,
            nowMs: now,
            expiresAtMs,
          }),
        });
        scheduleRender();
      }
    });

    window.addEventListener("resize", scheduleRender);
    scheduleRender();
    return () => {
      controls.destroy();
      controlsRef.current = null;
      if (raf) cancelAnimationFrame(raf);
      clearExpiry();
      window.removeEventListener("resize", scheduleRender);
      off?.();
    };
  }, []);

  return <>
    <canvas ref={canvasRef} className="overlay-canvas" />
    {idle && hovered && <>
      <div className="drawing-outline" style={{
        left: hovered.left - 6, top: hovered.top - 6,
        width: hovered.right - hovered.left + 12, height: hovered.bottom - hovered.top + 12,
      }} />
      <button className="overlay-close drawing-close" aria-label={t("Close drawing")} title={t("Close drawing")}
        style={{ left: Math.min(innerWidth - 32, Math.max(4, hovered.right - 10)),
                 top: Math.min(innerHeight - 32, Math.max(4, hovered.top - 20)) }}
        onClick={() => {
          controlsRef.current?.reset();
          window.skydiveShell?.editDrawing?.({ group_id: hovered.group, remove: true });
        }}>×</button>
    </>}
    <div ref={answersRef} style={{ visibility: idle ? "visible" : "hidden" }}>
      {answers.map(answer => (
        <div className="overlay-answer" key={answer.id} style={{ zIndex: raised === answer.id ? 1 : 0 }}
          onPointerDown={() => setRaised(answer.id)}>
          <div className="answer-text" dir="auto"><span>{answer.text}</span></div>
          <button className="overlay-close answer-close" aria-label={t("Close answer")}
            onClick={() => {
              controlsRef.current?.reset();
              setAnswers(prev => prev.filter(other => other.id !== answer.id));
            }}>×</button>
        </div>
      ))}
    </div>
  </>;
}
