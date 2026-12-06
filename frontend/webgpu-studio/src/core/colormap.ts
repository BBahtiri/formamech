import type { OverlayMode } from "./types";

type RgbStop = readonly [number, number, number];

const VIRIDIS_STOPS: readonly RgbStop[] = [
  [0.267, 0.005, 0.329],
  [0.23, 0.322, 0.546],
  [0.128, 0.567, 0.551],
  [0.369, 0.789, 0.383],
  [0.993, 0.906, 0.144],
];

const INFERNO_STOPS: readonly RgbStop[] = [
  [0.09, 0.05, 0.24],
  [0.39, 0.08, 0.45],
  [0.76, 0.23, 0.32],
  [0.97, 0.52, 0.14],
  [0.99, 0.96, 0.55],
];

const CIVIDIS_STOPS: readonly RgbStop[] = [
  [0.0, 0.135, 0.305],
  [0.256, 0.305, 0.422],
  [0.49, 0.486, 0.471],
  [0.742, 0.684, 0.434],
  [0.996, 0.906, 0.218],
];

function sampleStops(stops: readonly RgbStop[], tRaw: number): [number, number, number] {
  const t = Number.isFinite(tRaw) ? Math.min(1, Math.max(0, tRaw)) : 0;
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    a[0] + (b[0] - a[0]) * frac,
    a[1] + (b[1] - a[1]) * frac,
    a[2] + (b[2] - a[2]) * frac,
  ];
}

export function sampleOverlayColor(
  mode: OverlayMode,
  t: number,
): [number, number, number] {
  if (mode === "nfcp_upper") return sampleStops(INFERNO_STOPS, t);
  if (mode === "nfcp_width") return sampleStops(CIVIDIS_STOPS, t);
  return sampleStops(VIRIDIS_STOPS, t);
}

export function overlayGradientCss(mode: OverlayMode): string {
  const stops =
    mode === "nfcp_upper"
      ? INFERNO_STOPS
      : mode === "nfcp_width"
        ? CIVIDIS_STOPS
        : VIRIDIS_STOPS;
  const hexes = stops.map(
    ([r, g, b]) =>
      `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`,
  );
  return `linear-gradient(90deg, ${hexes.join(", ")})`;
}

export function overlayMetadata(mode: OverlayMode): {
  label: string;
  unit: string;
  description: string;
} {
  switch (mode) {
    case "von_mises":
      return {
        label: "Von Mises stress",
        unit: "MPa",
        description: "Nominal predicted equivalent Cauchy stress field",
      };
    case "nfcp_upper":
      return {
        label: "NFCP 95% certified upper bound",
        unit: "MPa",
        description: "Simultaneous whole-domain Banach sup-norm upper envelope",
      };
    case "nfcp_width":
      return {
        label: "NFCP uncertainty half-width",
        unit: "MPa",
        description: "Spatial conformal radius across the deformed surface",
      };
    case "displacement":
      return {
        label: "Displacement magnitude",
        unit: "mm",
        description: "Euclidean 3D nodal deformation norm",
      };
  }
}

export function arrayMinMax(values: Float32Array): [number, number] {
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (Number.isFinite(v)) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (hi <= lo) return [lo, lo + 1e-6];
  return [lo, hi];
}
