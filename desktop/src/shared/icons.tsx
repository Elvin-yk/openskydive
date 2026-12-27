import React from "react";

function Icon({ size = 16, children }: { size?: number; children: React.ReactNode }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{children}</svg>
  );
}

type Size = { size?: number };

export const MicIcon = ({ size }: Size) => <Icon size={size}>
  <rect x="9" y="2.5" width="6" height="11.5" rx="3" /><path d="M5 11a7 7 0 0 0 14 0" /><path d="M12 18v3.5" />
</Icon>;
export const SendIcon = ({ size }: Size) => <Icon size={size}><path d="M12 19.5V5" /><path d="m5.5 11 6.5-6.5L18.5 11" /></Icon>;
export const StopIcon = ({ size = 16 }: Size) => (
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true"><rect x="5.5" y="5.5" width="13" height="13" rx="3" fill="currentColor" /></svg>
);
export const PlayIcon = ({ size = 16 }: Size) => (
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.2v13.6a.8.8 0 0 0 1.2.7l10.6-6.8a.8.8 0 0 0 0-1.4L9.2 4.5A.8.8 0 0 0 8 5.2Z" fill="currentColor" /></svg>
);
export const HistoryIcon = ({ size }: Size) => <Icon size={size}><path d="M4 6.5h16M4 12h16M4 17.5h10" /></Icon>;
export const SettingsIcon = ({ size }: Size) => <Icon size={size}>
  <path d="M4 7.5h9M19 7.5h1M4 16.5h1M11 16.5h9" /><circle cx="16" cy="7.5" r="2.7" /><circle cx="8" cy="16.5" r="2.7" />
</Icon>;
export const CloseIcon = ({ size }: Size) => <Icon size={size}><path d="m6.5 6.5 11 11M17.5 6.5l-11 11" /></Icon>;
export const ShieldIcon = ({ size }: Size) => <Icon size={size}><path d="M12 3.2 5 6v5.4c0 4.3 2.9 7.8 7 9.4 4.1-1.6 7-5.1 7-9.4V6Z" /></Icon>;
export const ChevronIcon = ({ size }: Size) => <Icon size={size}><path d="m6.5 9.5 5.5 5.5 5.5-5.5" /></Icon>;
export const CheckIcon = ({ size }: Size) => <Icon size={size}><path d="m5 12.5 4.5 4.5L19 7.5" /></Icon>;
