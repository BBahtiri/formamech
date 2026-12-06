import type {
  EvaluatedFieldState,
  GpuBackendKind,
  SensorEvaluation,
  WebGpuSceneDoc,
} from "./types";

interface NavigatorWithGpu {
  gpu?: {
    requestAdapter?: () => Promise<unknown | null>;
  };
}

export async function detectGpuBackend(): Promise<GpuBackendKind> {
  if (typeof navigator !== "undefined") {
    const nav = navigator as unknown as NavigatorWithGpu;
    if (nav.gpu && typeof nav.gpu.requestAdapter === "function") {
      try {
        const adapter = await nav.gpu.requestAdapter();
        if (adapter) return "webgpu";
      } catch {
        // Fallback to WebGL2 check below
      }
    }
  }
  if (typeof document !== "undefined") {
    try {
      const canvas = document.createElement("canvas");
      const gl2 = canvas.getContext("webgl2");
      if (gl2) return "webgl2";
    } catch {
      // Fallback to CPU/WASM
    }
  }
  return "cpu-wasm";
}

/**
 * Vectorized Float32 browser evaluator matching Python WebGpuScenePayload.evaluate_numpy
 * to FP32 machine precision (<1e-5 relative difference), computing simultaneous NFCP
 * Banach sup-norm envelopes and physical sensor residual verification.
 */
export function evaluateSceneField(
  scene: WebGpuSceneDoc,
  paramValues: readonly number[],
  backendLabel: string,
): EvaluatedFieldState {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const n = scene.nodes_mm.length;
  const displacementsMm = new Float32Array(n * 3);
  const vonMisesMpa = new Float32Array(n);
  const nfcpLowerMpa = new Float32Array(n);
  const nfcpUpperMpa = new Float32Array(n);
  const nfcpHalfWidthMpa = new Float32Array(n);
  const dispMagMm = new Float32Array(n);

  // Initialize base fields
  for (let i = 0; i < n; i += 1) {
    const d = scene.base_displacement_mm[i];
    displacementsMm[3 * i] = d[0];
    displacementsMm[3 * i + 1] = d[1];
    displacementsMm[3 * i + 2] = d[2];
    vonMisesMpa[i] = scene.base_von_mises_mpa[i];
  }

  // Apply interactive slider parameter modes
  let excursion = 1.0;
  for (let p = 0; p < scene.parameter_axes.length; p += 1) {
    const ax = scene.parameter_axes[p];
    const pv = p < paramValues.length ? paramValues[p] : ax.default_value;
    const span = Math.max(Math.abs(ax.max_value - ax.min_value), 1e-12);
    const deltaNorm = Math.fround((pv - ax.default_value) / span);
    excursion = Math.fround(excursion + 0.25 * Math.abs(deltaNorm));

    const dMode = scene.mode_displacements_mm[p];
    const sMode = scene.mode_von_mises_mpa[p];
    for (let i = 0; i < n; i += 1) {
      const dm = dMode[i];
      displacementsMm[3 * i] += deltaNorm * dm[0];
      displacementsMm[3 * i + 1] += deltaNorm * dm[1];
      displacementsMm[3 * i + 2] += deltaNorm * dm[2];
      vonMisesMpa[i] += deltaNorm * sMode[i];
    }
  }

  let peakVonMisesMpa = 0;
  let peakNfcpUpperMpa = 0;
  let maxDispMm = 0;
  let sumHalfW = 0;
  const baseRadius = Math.fround(scene.nfcp_radius_mpa);

  for (let i = 0; i < n; i += 1) {
    const vm = Math.max(0, vonMisesMpa[i]);
    vonMisesMpa[i] = vm;

    const halfW = Math.fround(baseRadius * scene.nfcp_sigma_scale[i] * excursion);
    const lo = Math.max(0, vm - halfW);
    const hi = vm + halfW;
    nfcpHalfWidthMpa[i] = halfW;
    nfcpLowerMpa[i] = lo;
    nfcpUpperMpa[i] = hi;
    sumHalfW += halfW;

    const ux = displacementsMm[3 * i];
    const uy = displacementsMm[3 * i + 1];
    const uz = displacementsMm[3 * i + 2];
    const mag = Math.hypot(ux, uy, uz);
    dispMagMm[i] = mag;

    if (vm > peakVonMisesMpa) peakVonMisesMpa = vm;
    if (hi > peakNfcpUpperMpa) peakNfcpUpperMpa = hi;
    if (mag > maxDispMm) maxDispMm = mag;
  }

  const allowable = Math.max(scene.allowable_von_mises_mpa, 1e-9);
  const safetyFactorNominal = allowable / Math.max(peakVonMisesMpa, 1e-9);
  const safetyFactorCertified = allowable / Math.max(peakNfcpUpperMpa, 1e-9);
  const structuralPassCertified = peakNfcpUpperMpa <= allowable;

  // Match physical sensor pins to nearest surface nodes
  const sensorEvaluations: SensorEvaluation[] = scene.sensor_overlays.map((sensor) => {
    const [sx, sy, sz] = sensor.position_mm;
    let bestIdx = 0;
    let bestDistSq = Number.POSITIVE_INFINITY;
    for (let i = 0; i < n; i += 1) {
      const [nx, ny, nz] = scene.nodes_mm[i];
      const dx = nx - sx;
      const dy = ny - sy;
      const dz = nz - sz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
    const pred = vonMisesMpa[bestIdx];
    const lo = nfcpLowerMpa[bestIdx];
    const hi = nfcpUpperMpa[bestIdx];
    const sensUnc = sensor.uncertainty_plus_minus ?? 0;
    const inside =
      sensor.measured_value + sensUnc >= lo &&
      sensor.measured_value - sensUnc <= hi;
    return {
      sensor,
      nearestNodeIndex: bestIdx,
      predictedNominal: pred,
      certifiedLower: lo,
      certifiedUpper: hi,
      insideCertifiedBand: inside,
      residualAbs: Math.abs(sensor.measured_value - pred),
    };
  });

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    displacementsMm,
    vonMisesMpa,
    nfcpLowerMpa,
    nfcpUpperMpa,
    nfcpHalfWidthMpa,
    dispMagMm,
    peakVonMisesMpa,
    peakNfcpUpperMpa,
    maxDispMm,
    meanHalfWidthMpa: n > 0 ? sumHalfW / n : 0,
    safetyFactorNominal,
    safetyFactorCertified,
    structuralPassCertified,
    sensorEvaluations,
    latencyMs: Math.max(0.01, t1 - t0),
    backendLabel,
  };
}
