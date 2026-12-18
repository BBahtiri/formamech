import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { Button, Card, CostChip, EmptyState, EpistemicBanner, ReceiptChip, Spinner, Stat, StatusBadge } from "../kit";
import { useParametricBundles } from "../lib/bundles";
import { EDGE_OUTPUT_LABEL, EDGE_OUTPUT_UNIT, type EdgeRuntime, cApi, isEdgeRuntime } from "../lib/edgeRuntime";
import { formatNumber } from "../lib/run";
import { BundleQualification, ClaimBadge } from "./BundleQualification";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";

const us = (v: number | undefined) => (v == null ? "n/a" : `${formatNumber(v)} µs`);

/** What the C99 export is worth on a controller: measured latency, margins, the guard and what it lets through. */
export function EdgeRuntimeView({ result }: { result: EdgeRuntime }) {
  const d = result.distillation;
  const g = result.guard;
  const lat = result.latency;
  const e = result.efmi;
  const guarded = EDGE_OUTPUT_LABEL[g.output] ?? g.output;
  const parityBad = !result.parity.passed;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>{result.name} on a controller</h3>
          <ClaimBadge claim={result.claim_level} />
          <span className="muted mono">{result.output_dir}</span>
        </div>
        {result.warnings.length ? (
          <div className={`banner ${parityBad ? "banner-danger" : ""}`.trim()} role={parityBad ? "alert" : "status"}>
            <span className="eyebrow">Before you deploy</span>
            <ul style={{ margin: 0 }}>
              {result.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </div>
        ) : null}
        <div className="grid grid-3">
          <Stat
            label="One evaluation"
            value={lat.measured ? us(lat.eval?.median_us) : "not measured"}
            hint={lat.measured ? `median, p99 ${us(lat.eval?.p99_us)}` : lat.reason}
          />
          <Stat
            label="Evaluation and safety filter"
            value={lat.measured ? us(lat.eval_and_filter?.median_us) : "not measured"}
            hint={lat.measured ? `median, p99 ${us(lat.eval_and_filter?.p99_us)}` : undefined}
          />
          <Stat
            label="Memory"
            value={`${formatNumber(result.runtime.static_ram_bytes)} bytes`}
            hint={result.runtime.zero_heap_verified ? "static, no heap (audited)" : "heap audit failed"}
          />
        </div>
        {lat.measured ? (
          <p className="muted">
            Timed on the machine that ran the export ({lat.machine?.system} {lat.machine?.machine}, {lat.compiler}{" "}
            <span className="mono">{lat.flags?.join(" ")}</span>), not on your controller. The benchmark source is in the
            files below, so you can time it on the target.
          </p>
        ) : null}
        <div className="row">
          <StatusBadge tone={parityBad ? "refused" : "ok"}>{parityBad ? "C does not match" : "C matches"}</StatusBadge>
          <span className="muted">
            Compiled C against the distilled network on {result.parity.samples_checked} designs: largest difference{" "}
            <span className="mono">{formatNumber(result.parity.max_abs_error)}</span> (tolerance{" "}
            <span className="mono">{formatNumber(result.parity.tolerance)}</span>
            {result.parity.native_compiler_used ? `, ${result.parity.native_compiler_used}` : ", no C compiler, checked in Python"}).
          </span>
        </div>

        <table className="table" aria-label="Outputs and their margins">
          <thead>
            <tr>
              <th>Output</th>
              <th>Margin added to the upper bound</th>
              <th>Largest calibration error</th>
            </tr>
          </thead>
          <tbody>
            {d.margin.map((m, i) => (
              <tr key={m.output}>
                <td>
                  {EDGE_OUTPUT_LABEL[m.output] ?? m.output}
                  {i === 0 ? <span className="muted"> (guarded)</span> : null}
                </td>
                <td className="mono">
                  {formatNumber(m.value)} {m.unit}
                </td>
                <td className="mono">
                  {formatNumber(d.calibration_max_error[i]?.value ?? Number.NaN)} {m.unit}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          Distilled from {d.training_designs} designs the surrogate served, with a margin calibrated on{" "}
          {d.calibration_designs} more to cover {formatNumber(100 * d.coverage)} % of designs in the box at once for every
          output. The margin covers the gap between the C and the surrogate; how far the surrogate is from FEM is what its
          qualification says.
        </p>

        <div className="stack" style={{ gap: 4 }}>
          <span className="eyebrow">Guard and safety filter</span>
          <span>
            The C refuses inputs outside a region around the designs the surrogate served (it returns the distance in{" "}
            <span className="mono">ood</span> and the filter holds). The surrogate refused {g.surrogate_refused} of the{" "}
            {d.training_designs + d.training_refused + d.calibration_designs + d.calibration_refused} designs it was asked
            {Object.keys(g.refusal_reasons).length
              ? ` (${Object.entries(g.refusal_reasons)
                  .map(([k, n]) => `${k}: ${n}`)
                  .join(", ")})`
              : ""}
            ; {g.refused_admitted_by_guard} of those fall inside the C&apos;s region.
          </span>
          <span className="muted">
            {g.active ? (
              <>
                The filter keeps the upper bound on {guarded.toLowerCase()} under{" "}
                <span className="mono">
                  {formatNumber(g.limit ?? Number.NaN)} {EDGE_OUTPUT_UNIT[g.output] ?? ""}
                </span>
                , treating the inputs as states driven by your command.
              </>
            ) : (
              "No limit was set, so inside the region the filter passes the command through; outside it still holds."
            )}
          </span>
        </div>

        {e ? (
          <div className="row">
            <StatusBadge tone={e.within_timing_budget && e.within_ram_budget ? "ok" : "fallback"}>
              {e.within_timing_budget && e.within_ram_budget ? "fits the budget" : "over budget"}
            </StatusBadge>
            <span className="muted">
              eFMI container for <span className="mono">{e.target_mcu}</span>: about{" "}
              <span className="mono">{us(e.estimated_exec_us)}</span> per step, an estimate from the FLOP count, not a
              measurement.
            </span>
          </div>
        ) : null}

        <div className="stack" style={{ gap: 4 }}>
          <span className="eyebrow">Calls on the controller</span>
          {cApi(result.name).map((c) => (
            <code key={c} className="mono">
              {c}
            </code>
          ))}
          <span className="muted">
            Inputs, in order: {result.inputs.map((i) => `${i.name} (${i.unit || "no unit"})`).join(", ")}. Include{" "}
            <span className="mono">c99/{result.name}.h</span> and compile <span className="mono">c99/{result.name}.c</span> with
            your firmware.
          </span>
        </div>
        <div className="row">
          <ReceiptChip sha={result.manifest_sha256} />
          <Button variant="tertiary" onClick={() => void api.downloadArtifact(result.manifest_path)}>
            Download the manifest
          </Button>
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

const view = (r: unknown) => (isEdgeRuntime(r) ? <EdgeRuntimeView result={r} /> : null);

/** Put a trained surrogate on a controller: pick it, say what to guard, build and time the C. */
export function EdgeRuntimeExport() {
  const qc = useQueryClient();
  const { bundles, loading, preferred } = useParametricBundles();
  const [chosen, setChosen] = useState("");
  const [output, setOutput] = useState("peak_von_mises_mpa");
  const [limit, setLimit] = useState("");
  const [rate, setRate] = useState("1000");
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (loading) return <Spinner />;
  const dir = bundles.some((b) => b.dir === chosen) ? chosen : preferred;
  const current = bundles.find((b) => b.dir === dir);
  if (!current) {
    return (
      <EmptyState
        title="No trained surrogate to put on a controller"
        detail="Train a parametric surrogate on the Surrogate page first. The C runtime is distilled from it."
        action={
          <Link to="/p/surrogate" className="btn btn-secondary">
            Open Surrogate
          </Link>
        }
      />
    );
  }
  const other = output === "peak_von_mises_mpa" ? "max_displacement_mm" : "peak_von_mises_mpa";
  const limitNum = limit.trim() === "" ? null : Number(limit);
  const rateNum = Number(rate);
  const invalid = (limitNum !== null && !Number.isFinite(limitNum)) || !(rateNum > 0);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const args: Record<string, unknown> = { bundle_path: dir, outputs: [output, other], control_rate_hz: rateNum };
      if (limitNum !== null) args.guard_limit = limitNum;
      const job = await api.submitJob("export.c99_edge_runtime", args, false);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <div className="stack">
        <p className="muted">
          Turns your surrogate into a small C file a controller can call every cycle: it returns the stress and
          displacement for a design with a calibrated upper bound, refuses designs it was not built for, and runs a safety
          filter that keeps the bound under your limit. It has no heap and is timed in microseconds here.
        </p>
        <div className="row">
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Surrogate</span>
            <select aria-label="Surrogate for the controller" value={dir} onChange={(e) => setChosen(e.target.value)}>
              {bundles.map((b) => (
                <option key={b.dir} value={b.dir}>
                  {b.dir}
                </option>
              ))}
            </select>
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Guarded output</span>
            <select aria-label="Guarded output" value={output} onChange={(e) => setOutput(e.target.value)}>
              {["peak_von_mises_mpa", "max_displacement_mm"].map((o) => (
                <option key={o} value={o}>
                  {EDGE_OUTPUT_LABEL[o]}
                </option>
              ))}
            </select>
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Limit ({EDGE_OUTPUT_UNIT[output]})</span>
            <input aria-label={`Limit in ${EDGE_OUTPUT_UNIT[output]}`} inputMode="decimal" placeholder="none" value={limit} onChange={(e) => setLimit(e.target.value)} />
          </label>
          <label className="stack" style={{ gap: 4 }}>
            <span className="muted">Control rate (Hz)</span>
            <input aria-label="Control rate in Hz" inputMode="decimal" value={rate} onChange={(e) => setRate(e.target.value)} />
          </label>
        </div>
        <BundleQualification dir={dir} bundleHash={current.manifest.bundle_hash} allowQualify={false} />
        <div className="row">
          <Button variant="primary" disabled={busy || invalid} onClick={() => void run()}>
            Build the C runtime
          </Button>
          {busy ? <Spinner label="Starting" /> : null}
          <CostChip cost="SURROGATE" />
          <span className="muted">About 220 surrogate predictions, no FEM. Writes exports/c99/formamech_edge.</span>
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {jobId ? <JobCard jobId={jobId} renderResult={(env) => (env.ok ? view(env.result) : null)} /> : null}
        <details>
          <summary className="muted" style={{ cursor: "pointer" }}>
            More options: outputs, sample counts, coverage, precision, target clock, name
          </summary>
          <CapabilityTool
            capability="export.c99_edge_runtime"
            title="All options"
            intro="Every setting of the export. The first output is the one the safety filter guards."
            initial={{ bundle_path: dir }}
            runLabel="Build the C runtime"
            view={view}
          />
        </details>
      </div>
    </Card>
  );
}
