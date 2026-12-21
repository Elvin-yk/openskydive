import React, { useEffect, useRef } from "react";
import type { OverlayEventMessage } from "../shared/types";
import {
  activeSnapshotItems,
  legacyVisualFromAnnotation,
  legacyVisualFromAutoOverlay,
  legacyVisualFromOverlayAction,
  normalizeEpochMs,
  normalizeSnapshot,
  renderSnapshot,
  type LegacyVisual,
  type OverlaySnapshot,
} from "../shared/overlayScene";

export function OverlayApp() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapshotRef = useRef<OverlaySnapshot | null>(null);
  const legacyRef = useRef<LegacyVisual[]>([]);
  const fallbackRef = useRef<LegacyVisual[]>([]);
  const snapshotSeenRef = useRef(false);
  const screenRef = useRef<[number, number]>([window.innerWidth, window.innerHeight]);
  const seqRef = useRef(0);

  useEffect(() => {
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
        return;
      }
      if (msg.kind === "clear") {
        snapshotRef.current = null;
        legacyRef.current = [];
        fallbackRef.current = [];
        return;
      }
      if (msg.kind === "overlay_snapshot") {
        const normalized = normalizeSnapshot(msg.snapshot);
        if (!normalized) return;
        snapshotSeenRef.current = true;
        screenRef.current = normalized.screen;
        fallbackRef.current = [];
        snapshotRef.current = activeSnapshotItems(normalized, now).length > 0 ? normalized : null;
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
      }
    });

    let raf = 0;
    const render = () => {
      const canvas = canvasRef.current;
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
          const now = Date.now();
          legacyRef.current = legacyRef.current.filter((v) => v.expiresAtMs > now);
          fallbackRef.current = fallbackRef.current.filter((v) => v.expiresAtMs > now);
          if (snapshotRef.current) {
            if (activeSnapshotItems(snapshotRef.current, now).length === 0) {
              snapshotRef.current = null;
            }
          }
          const snapshot = snapshotRef.current;
          const legacy = [...legacyRef.current, ...fallbackRef.current];
          renderSnapshot(ctx, snapshot, w, h, now, { clear: true, legacy });
        }
      }
      raf = requestAnimationFrame(render);
    };

    raf = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(raf);
      off?.();
    };
  }, []);

  return <canvas ref={canvasRef} className="overlay-canvas" />;
}
