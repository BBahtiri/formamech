/** Result of export.c99_edge_runtime: a surrogate distilled into heap-free C99 for a controller. */

export const EDGE_SCHEMA = "formamech.c99-edge-export-v1";

export const EDGE_OUTPUT_LABEL: Record<string, string> = {
  peak_von_mises_mpa: "Peak stress",
  max_displacement_mm: "Largest displacement",
  compliance_n_mm: "Compliance",
  volume_mm3: "Volume",
};

export const EDGE_OUTPUT_UNIT: Record<string, string> = {
  peak_von_mises_mpa: "MPa",
  max_displacement_mm: "mm",
  compliance_n_mm: "N mm",
  volume_mm3: "mm³",
};

interface Timing {
  median_us: number;
  p99_us: number;
  min_us: number;
}

interface PerOutput {
  output: string;
  unit: string;
  value: number;
}

export interface EdgeRuntime {
  schema: typeof EDGE_SCHEMA;
  name: string;
  bundle_path: string;
  output_dir: string;
  manifest_path: string;
  manifest_sha256: string;
  claim_level: string;
  precision: string;
  inputs: { name: string; lower: number; upper: number; unit: string }[];
  outputs: { name: string; unit: string }[];
  distillation: {
    training_designs: number;
    training_refused: number;
    calibration_designs: number;
    calibration_refused: number;
    hidden: number;
    train_rmse_standardised: number;
    coverage: number;
    margin: PerOutput[];
    calibration_max_error: PerOutput[];
  };
  guard: {
    output: string;
    limit: number | null;
    active: boolean;
    ood_radius_normalised: number;
    ood_note: string;
    surrogate_refused: number;
    refusal_reasons: Record<string, number>;
    refused_admitted_by_guard: number;
  };
  runtime: {
    zero_heap_verified: boolean;
    static_ram_bytes: number;
    parameter_count: number;
    flops_per_step: number;
    source_sha256: string;
  };
  parity: {
    passed: boolean;
    max_abs_error: number;
    samples_checked: number;
    tolerance: number;
    native_compiler_used: string | null;
  };
  latency: {
    measured: boolean;
    reason?: string;
    eval?: Timing;
    eval_and_filter?: Timing;
    compiler?: string;
    compiler_version?: string;
    flags?: string[];
    machine?: { system: string; machine: string; processor: string };
  };
  efmi: {
    target_mcu: string;
    static_ram_bytes: number;
    estimated_exec_us: number;
    within_ram_budget: boolean;
    within_timing_budget: boolean;
    estimate_note: string;
  } | null;
  files: { path: string; sha256: string }[];
  warnings: string[];
  scope: string;
}

export function isEdgeRuntime(doc: unknown): doc is EdgeRuntime {
  return typeof doc === "object" && doc !== null && (doc as { schema?: unknown }).schema === EDGE_SCHEMA;
}

/** The C calls a controller makes, with this export's prefix. */
export function cApi(prefix: string): string[] {
  return [
    `${prefix}_eval(x, y, y_upper, &ood)`,
    `${prefix}_hocbf_filter(q, qdot, u_nom, u_safe, &h, &state)`,
  ];
}
