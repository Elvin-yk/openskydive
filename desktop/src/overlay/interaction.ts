import { createOverlayMapper, renderOverlayItem, type OverlayItem, type OverlaySnapshot } from "../shared/overlayScene";

export interface Drawing {
  group: string;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

// Sample the strokes, text and fills once per finished scene. Use plain paint
// so the glass brush's decorative glow cannot block clicks between strokes.
const CELL = 4;

function drawingMap(snapshot: OverlaySnapshot | null) {
  const groups = new Map<string, OverlayItem[]>();
  for (const item of snapshot?.items ?? []) {
    if (!item.kept || !item.group_id) continue;
    if (!groups.has(item.group_id)) groups.set(item.group_id, []);
    groups.get(item.group_id)!.push(item);
  }
  if (!groups.size || !snapshot) return null;
  const surface = document.createElement("canvas");
  const w = Math.ceil(innerWidth / CELL), h = Math.ceil(innerHeight / CELL);
  surface.width = w;
  surface.height = h;
  const ctx = surface.getContext("2d", { willReadFrequently: true });
  if (!ctx || !w || !h) return null;
  ctx.scale(1 / CELL, 1 / CELL);
  const mapper = createOverlayMapper(snapshot.screen, innerWidth, innerHeight);
  const pixels = new Uint16Array(w * h);
  const drawings: Drawing[] = [];
  for (const [group, items] of groups) {
    ctx.clearRect(0, 0, w * CELL, h * CELL);
    for (const item of items) renderOverlayItem(ctx, item, mapper, "classic");
    const { data } = ctx.getImageData(0, 0, w, h);
    const box = { group, left: innerWidth, top: innerHeight, right: 0, bottom: 0 };
    const index = drawings.push(box);
    for (let i = 0; i < pixels.length; i++) {
      if (!data[i * 4 + 3]) continue;
      pixels[i] = index;
      const x = (i % w) * CELL, y = Math.floor(i / w) * CELL;
      box.left = Math.min(box.left, x);
      box.top = Math.min(box.top, y);
      box.right = Math.min(innerWidth, Math.max(box.right, x + CELL));
      box.bottom = Math.min(innerHeight, Math.max(box.bottom, y + CELL));
    }
  }
  return {
    mapper,
    drawings,
    hit(x: number, y: number) {
      const col = Math.floor(x / CELL), row = Math.floor(y / CELL);
      if (col < 0 || row < 0 || col >= w || row >= h) return;
      const direct = pixels[row * w + col];
      if (direct) return drawings[direct - 1];
      // Include one adjacent cell so thin pen marks are easy to grab.
      let index = 0;
      for (let j = Math.max(0, row - 1); j <= Math.min(h - 1, row + 1); j++) {
        for (let i = Math.max(0, col - 1); i <= Math.min(w - 1, col + 1); i++) {
          index = Math.max(index, pixels[j * w + i]);
        }
      }
      return drawings[index - 1];
    },
  };
}

const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(n, max));

function placeAnswer(node: HTMLElement, x: number, y: number) {
  // Leave room to reach the close button outside the text.
  node.style.left = clamp(x, 12, innerWidth - node.offsetWidth - 36) + "px";
  node.style.top = clamp(y, 14, innerHeight - node.offsetHeight - 12) + "px";
}

export function arrangeAnswers(container: HTMLElement, drawings: Drawing[]) {
  const occupied: Array<Pick<Drawing, "left" | "top" | "right" | "bottom">> = [...drawings];
  for (const node of container.querySelectorAll<HTMLElement>(".overlay-answer")) {
    // Only choose a position on arrival. A later sketch or reply cannot move older text.
    if (node.style.left) {
      placeAnswer(node, node.offsetLeft, node.offsetTop);
    } else {
      const w = node.offsetWidth, h = node.offsetHeight;
      const right = innerWidth - w - 36, top = Math.round(innerHeight * 0.09);
      const rows = [top, ...occupied.map(box => box.bottom + 20).sort((a, b) => a - b)];
      const columns = [right, 24, Math.round(right / 2)];
      let x = right, y = top;
      search: for (const left of columns) {
        for (const row of rows) {
          if (row + h > innerHeight - 12) continue;
          if (occupied.some(box => left < box.right + 36 && left + w + 36 > box.left &&
              row < box.bottom + 16 && row + h + 16 > box.top)) continue;
          x = left;
          y = row;
          break search;
        }
      }
      placeAnswer(node, x, y);
    }
    occupied.push(node.getBoundingClientRect());
  }
}

type Drag = { id: number; x: number; y: number } & (
  { drawing: Drawing } | { answer: HTMLElement; left: number; top: number }
);

export function attachControls(canvas: HTMLCanvasElement, repaint: () => void,
                               onHover: (drawing: Drawing | undefined) => void) {
  let scene: OverlaySnapshot | null = null;
  let map: ReturnType<typeof drawingMap> = null;
  let idle = false, interactive = false;
  let hovered: Drawing | undefined;
  let hoveredAnswer: HTMLElement | undefined;
  let drag: Drag | undefined;
  let preview: { group: string; x: number; y: number } | undefined;
  let pending = 0;

  function hover(drawing?: Drawing, capture = false, answer?: HTMLElement) {
    if (answer !== hoveredAnswer) {
      hoveredAnswer?.removeAttribute("data-hover");
      hoveredAnswer = answer;
      answer?.setAttribute("data-hover", "");
    }
    if (drawing !== hovered) {
      hovered = drawing;
      onHover(drawing);
    }
    if (capture !== interactive) {
      interactive = capture;
      window.skydiveShell?.setOverlayInteractive?.(capture);
    }
    canvas.style.cursor = drag ? "grabbing" : capture ? "grab" : "";
  }

  function pointer(x: number, y: number) {
    if (!idle || drag) return;
    const element = document.elementFromPoint(x, y);
    const answer = element?.closest<HTMLElement>(".overlay-answer");
    if (answer) return hover(undefined, true, answer);
    if (element?.closest(".drawing-close")) return hover(hovered, true);
    const hit = !pending && map?.hit(x, y);
    if (hit) return hover(hit, true);
    // Keep the close button reachable across the empty ends of short lines.
    if (hoveredAnswer) {
      const box = hoveredAnswer.getBoundingClientRect();
      if (x >= box.left && x <= box.right + 28 && y >= box.top - 10 && y <= box.bottom) {
        return hover(undefined, false, hoveredAnswer);
      }
    }
    // Keep the button visible on the way across a hollow drawing to its corner.
    if (hovered && x >= hovered.left - 24 && x <= hovered.right + 24 &&
        y >= hovered.top - 24 && y <= hovered.bottom + 24) return hover(hovered);
    hover();
  }

  function down(e: PointerEvent) {
    if (!idle || drag || !e.isPrimary || e.button !== 0 || !(e.target instanceof Element) ||
        e.target.closest("button")) return;
    const start = { id: e.pointerId, x: e.clientX, y: e.clientY };
    const answer = e.target.closest<HTMLElement>(".overlay-answer");
    if (answer) {
      drag = { ...start, answer, left: answer.offsetLeft, top: answer.offsetTop };
    } else {
      const drawing = !pending && map?.hit(start.x, start.y);
      if (!drawing) return;
      drag = { ...start, drawing };
    }
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    hover(undefined, true);
  }

  function move(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if ("answer" in drag) {
      placeAnswer(drag.answer, drag.left + dx, drag.top + dy);
    } else {
      const box = drag.drawing;
      preview = { group: box.group, x: clamp(dx, -box.left, innerWidth - box.right),
        y: clamp(dy, -box.top, innerHeight - box.bottom) };
      repaint();
    }
  }

  function up(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    move(e);
    if ("drawing" in drag && preview && map) {
      const dx = Math.round(preview.x / map.mapper.scaleX), dy = Math.round(preview.y / map.mapper.scaleY);
      if (dx || dy) {
        // Hold the preview until the service replies, even if it rejects a stale edit.
        pending = window.setTimeout(reset, 1500);
        window.skydiveShell?.editDrawing?.({ group_id: preview.group, dx, dy });
      } else {
        preview = undefined;
      }
    }
    drag = undefined;
    pointer(e.clientX, e.clientY);
  }

  function reset() {
    if (drag && canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
    drag = undefined;
    window.clearTimeout(pending);
    pending = 0;
    if (preview) {
      preview = undefined;
      repaint();
    }
    hover();
  }

  function refresh() {
    reset();
    map = idle ? drawingMap(scene) : null;
  }

  const mouse = (e: MouseEvent) => pointer(e.clientX, e.clientY);
  const leave = () => { if (!drag) hover(); };
  const cancel = (e: PointerEvent) => { if (e.pointerId === drag?.id) reset(); };
  const listeners = new AbortController();
  const options = { signal: listeners.signal };
  // Electron forwards mousemove even while all clicks go to the app underneath.
  window.addEventListener("mousemove", mouse, options);
  document.addEventListener("mouseleave", leave, options);
  window.addEventListener("pointerdown", down, options);
  window.addEventListener("pointermove", move, options);
  window.addEventListener("pointerup", up, options);
  window.addEventListener("pointercancel", cancel, options);
  window.addEventListener("lostpointercapture", cancel, options);
  window.addEventListener("blur", reset, options);
  window.addEventListener("resize", refresh, options);
  return {
    get preview() { return preview; },
    get drawings() { return map?.drawings ?? []; },
    scene(next: OverlaySnapshot | null) {
      scene = next;
      if (drag && "answer" in drag) map = drawingMap(next);
      else refresh();
    },
    idle(value: boolean) {
      if (idle !== value) {
        idle = value;
        refresh();
      }
    },
    pointer,
    reset,
    destroy() { listeners.abort(); reset(); },
  };
}
