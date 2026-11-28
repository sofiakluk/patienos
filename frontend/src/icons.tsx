// Inline stroke icons (decorative: always aria-hidden; buttons carry the label).

type Props = { size?: number };

const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 2,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
});

export const MicIcon = ({ size = 20 }: Props) => (
  <svg {...base(size)}>
    <rect x="9" y="2" width="6" height="12" rx="3" />
    <path d="M5 10a7 7 0 0 0 14 0" />
    <path d="M12 17v4" />
  </svg>
);

export const MicOffIcon = ({ size = 20 }: Props) => (
  <svg {...base(size)}>
    <path d="M3 3l18 18" />
    <path d="M9 9v1a3 3 0 0 0 5.1 2.1M15 9.3V5a3 3 0 0 0-5.7-1.3" />
    <path d="M5 10a7 7 0 0 0 11.5 5.4M19 10a7 7 0 0 1-.6 2.8" />
    <path d="M12 17v4" />
  </svg>
);

export const KeyboardIcon = ({ size = 16 }: Props) => (
  <svg {...base(size)}>
    <rect x="3" y="6" width="18" height="12" rx="2" />
    <path d="M7 10h1M11 10h1M15 10h2M7 14h10" />
  </svg>
);

export const ArrowIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)} strokeWidth={2.2}>
    <path d="M5 12h14" />
    <path d="M13 6l6 6-6 6" />
  </svg>
);

export const ChevronIcon = ({ size = 18 }: Props) => (
  <svg {...base(size)} strokeWidth={2.2}>
    <path d="M9 6l6 6-6 6" />
  </svg>
);

export const CheckCircleIcon = ({ size = 18 }: Props) => (
  <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
    <circle cx="12" cy="12" r="10" fill="currentColor" />
    <path
      d="M7.5 12.5l3 3 6-6.5"
      fill="none"
      stroke="#fff"
      strokeWidth="2.4"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const UnlockIcon = ({ size = 14 }: Props) => (
  <svg {...base(size)} strokeWidth={2.4}>
    <rect x="5" y="11" width="14" height="10" rx="2" />
    <path d="M8 11V8a4 4 0 0 1 7.5-2" />
  </svg>
);

export const Logo = () => (
  <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
    <rect width="28" height="28" rx="8" fill="#2B50D6" />
    <path
      d="M7 15h4l2-5 3 9 2-4h3"
      fill="none"
      stroke="#fff"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const WarningIcon = ({ size = 14 }: Props) => (
  <svg {...base(size)}>
    <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" />
    <path d="M12 9v4" />
    <path d="M12 17h.01" />
  </svg>
);
