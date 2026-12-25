import React from "react";
import "./orb.css";

export type OrbMood =
  | "offline" | "idle" | "listening" | "transcribing" | "running" | "paused" | "confirm";

/** Decorative only. The surrounding control names the state for assistive technology. */
export function Orb({ mood, size, level = 0 }: { mood: OrbMood; size: number; level?: number }) {
  const style = { "--orb-size": `${size}px`, "--level": Math.min(1, Math.max(0, level)).toFixed(3) };
  return (
    <span className={`orb-visual ${mood}`} style={style as React.CSSProperties} aria-hidden="true">
      <span className="orb-cloud a" />
      <span className="orb-cloud b" />
      <span className="orb-horizon" />
    </span>
  );
}
