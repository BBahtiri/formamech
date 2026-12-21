import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope, Measurements, ReuseCosts } from "../api/types";
import { Button, Card, ReceiptChip, Stat, StatusBadge } from "../kit";
import { OPTION_LABEL, durationLabel } from "../lib/chartMath";
import { ChartLegend, ReuseChart } from "./ReuseChart";

const REVISIONS = [
  ["none", "No revision"],
  ["parameter_shift", "Parameter shift"],
  ["boundary_operator_change", "Boundary or operator change"],
  ["geometry_change", "Geometry change"],
] as const;

// Used until a real timing from this project's ledger replaces them.
const DEFAULTS: ReuseCosts = {
  fem_seconds: 120,
  inference_seconds: 0.02,
  lora_adapt_seconds: 300,
  retrain_seconds: 3600,
  recalibration_cases: 0,
  lora_rollback_probability: 0,
  fem_fallback_rate: 0,
};

type Key = "fem_seconds" | "inference_seconds" | "lora_adapt_seconds" | "retrain_seconds";
const FIELDS: { key: Key; label: string; role: keyof Measurements }[] = [
  { key: "fem_seconds", label: "One FEM solve (s)", role: "fem_seconds" },
  { key: "inference_seconds", label: "One surrogate prediction (s)", role: "inference_seconds" },
  { key: "lora_adapt_seconds", label: "LoRA adaptation (s)", role: "lora_adapt_seconds" },
  { key: "retrain_seconds", label: "Full retraining (s)", role: "retrain_seconds" },
];

/** Overlays measured timings from this project's ledger onto the defaults. */
export function mergeMeasured(base: ReuseCosts, m: Measurements | undefined): ReuseCosts {
  if (!m) return base;
  const next = { ...base };
  for (const f of FIELDS) {
    const v = m[f.role]?.value;
    if (typeof v === "number" && v > 0) next[f.key] = v;
  }
  return next;
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

/**
 * Revision reuse gate: should a revised design be re-solved, retrained or
 * adapted? The curves come from the same decision function as the recorded
 * capability, so the picture and the ledger entry cannot disagree.
 */
export function ReuseGate() {
  const qc = useQueryClient();
  const measured = useQuery({ queryKey: ["measurements"], queryFn: api.measurements });
  const [costs, setCosts] = useState<ReuseCosts>(DEFAULTS);
  const [touched, setTouched] = useState<Set<Key>>(new Set());
  const [revision, setRevision] = useState<string>("parameter_shift");
  const [queries, setQueries] = useState(500);
  const [recorded, setRecorded] = useState<Envelope | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Measured values fill every field the user has not edited.
  useEffect(() => {
    if (!measured.data) return;
    setCosts((cur) => {
      const merged = mergeMeasured(DEFAULTS, measured.data);
      const out = { ...cur };
      for (const f of FIELDS) if (!touched.has(f.key)) out[f.key] = merged[f.key];
      return out;
    });
  }, [measured.data, touched]);

  const debounced = useDebounced({ costs, revision, queries }, 250);
  const curves = useQuery({
    queryKey: ["reuse-curves", debounced],
    queryFn: () => api.reuseCurves(debounced.costs, debounced.revision, debounced.queries),
    placeholderData: (prev) => prev,
    retry: false,
  });

  const record = async () => {
    setError(null);
    try {
      const env = await api.invoke(
        "governance.decide_reuse",
        { costs, expected_queries: queries, revision },
        false,
      );
      setRecorded(env);
      void qc.invalidateQueries({ queryKey: ["project"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  const d = curves.data?.decision;
  const be = d ? Object.entries(d.break_even_queries).filter(([, v]) => v !== null) : [];

  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <div>
            <span className="eyebrow">Revision reuse gate</span>
            <h2 style={{ margin: 0 }}>Should we re-solve, retrain or adapt?</h2>
          </div>
          {d ? <StatusBadge tone="ok">{OPTION_LABEL[d.option] ?? d.option}</StatusBadge> : null}
        </div>

        <div className="grid grid-4">
          {FIELDS.map((f) => {
            const m = measured.data?.[f.role];
            const isMeasured = !touched.has(f.key) && m != null;
            return (
              <label key={f.key} className="stack" style={{ gap: 4 }}>
                <span className="muted">{f.label}</span>
                <input
                  type="number"
                  min={0}
                  step="any"
                  aria-label={f.label}
                  value={costs[f.key]}
                  onChange={(e) => {
                    setTouched((t) => new Set(t).add(f.key));
                    setCosts((c) => ({ ...c, [f.key]: Number(e.target.value) }));
                  }}
                />
                <span className="muted" style={{ fontSize: 12 }}>
                  {isMeasured
                    ? `measured: median of ${m.runs} run${m.runs === 1 ? "" : "s"} (${m.capability})`
                    : "default estimate"}
                </span>
              </label>
            );
          })}
        </div>

        <div className="row" style={{ alignItems: "flex-end" }}>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">What changed in the revision</span>
            <select
              aria-label="Revision kind"
              value={revision}
              onChange={(e) => setRevision(e.target.value)}
            >
              {REVISIONS.map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Sent back to FEM (%)</span>
            <input
              type="number"
              min={0}
              max={100}
              step="any"
              aria-label="Sent back to FEM (%)"
              value={Math.round(costs.fem_fallback_rate * 1000) / 10}
              onChange={(e) => {
                const pctValue = Math.min(100, Math.max(0, Number(e.target.value)));
                setCosts((c) => ({ ...c, fem_fallback_rate: pctValue / 100 }));
              }}
            />
            <span className="muted" style={{ fontSize: 12 }}>
              predictions whose check fails and are solved again; each costs both
            </span>
          </label>
          <label className="stack" style={{ gap: 4, minWidth: 260 }}>
            <span className="muted">Expected queries: {queries.toLocaleString()}</span>
            <input
              type="range"
              aria-label="Expected queries"
              min={0}
              max={5}
              step={0.05}
              value={Math.log10(Math.max(queries, 1))}
              onChange={(e) => setQueries(Math.round(10 ** Number(e.target.value)))}
              style={{ minHeight: 0, padding: 0 }}
            />
          </label>
        </div>

        {curves.error ? (
          <div className="banner" role="alert">
            {curves.error instanceof ApiError ? curves.error.message : String(curves.error)}
          </div>
        ) : null}

        {curves.data ? (
          <>
            <ReuseChart curves={curves.data} expectedQueries={queries} />
            <ChartLegend names={Object.keys(curves.data.series)} />
          </>
        ) : null}

        {d ? (
          <div className="grid grid-3">
            <Card>
              <Stat
                label={`total cost at ${queries.toLocaleString()} queries`}
                value={durationLabel(d.option_seconds[d.option] ?? 0)}
                hint={`vs ${durationLabel(d.option_seconds["fem_only"] ?? 0)} solving every case with FEM`}
              />
            </Card>
            {be.map(([name, v]) => (
              <Card key={name}>
                <Stat
                  label={`${OPTION_LABEL[name] ?? name} pays off after`}
                  value={`${Math.ceil(v as number).toLocaleString()} ${Math.ceil(v as number) === 1 ? "query" : "queries"}`}
                />
              </Card>
            ))}
          </div>
        ) : null}
        {d ? (
          <p className="muted">
            At {queries.toLocaleString()} expected queries the cheapest option is{" "}
            <strong>{(OPTION_LABEL[d.option] ?? d.option).toLowerCase()}</strong> (
            {durationLabel(d.option_seconds[d.option] ?? 0)}
            {d.option === "fem_only"
              ? ")."
              : `, against ${durationLabel(d.option_seconds["fem_only"] ?? 0)} with FEM).`}
          </p>
        ) : null}

        <div className="row">
          <Button variant="primary" onClick={() => void record()}>
            Record this decision
          </Button>
          <span className="muted">Writes a signed ledger entry so the choice can be audited later.</span>
          {recorded ? (
            <>
              <StatusBadge tone={recorded.ok ? "ok" : "refused"}>{recorded.ok ? "recorded" : "refused"}</StatusBadge>
              <ReceiptChip sha={recorded.receipt_sha256} />
            </>
          ) : null}
        </div>
        {error ? (
          <div className="banner" role="alert">
            {error}
          </div>
        ) : null}
      </div>
    </Card>
  );
}
