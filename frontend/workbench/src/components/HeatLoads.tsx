import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, CostChip, Spinner } from "../kit";
import { without } from "../lib/formArguments";
import {
  MAP_HEATING,
  PREDICT_HEATING,
  askedHeating,
  heatingMap,
  type HeatingAnswers,
  type HeatingMapDoc,
} from "../lib/heatingMap";
import { percent } from "../lib/partLoads";
import { useRuns } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { SELF_HEATING_CAPABILITY } from "../lib/selfHeating";
import { ResultView } from "../pages/ResultView";
import { BandChecks } from "./BandChecks";
import { CapabilityTool } from "./CapabilityTool";
import { HeatingAnswersResult, HeatingMapResult } from "./HeatingMap";
import { JobCard } from "./JobCard";
import { PartSection, Slider } from "./PartSection";

/** A slider over several powers of ten. */
function LogSlider({
  from,
  to,
  value,
  onChange,
  ...said
}: {
  label: string;
  shown: string;
  from: number;
  to: number;
  value: number;
  onChange: (v: number) => void;
}) {
  // Within rounding of an end, the end itself.
  const back = (v: number) => Math.min(to, Math.max(from, Number((10 ** v).toPrecision(3))));
  return (
    <Slider {...said} from={Math.log10(from)} to={Math.log10(to)} value={Math.log10(value)} onChange={(v) => onChange(back(v))} />
  );
}

/** Sliders for a load of the map, how warm it makes the part, and how far it can go. */
function TryHeating({ part, map }: { part: string; map: HeatingMapDoc }) {
  const qc = useQueryClient();
  const { strain_from, strain_to, frequency_from_hz, frequency_to_hz } = map.within;
  const middle = (a: number, b: number) => Number(Math.sqrt(a * b).toPrecision(2));
  const [strain, setStrain] = useState(middle(strain_from, strain_to));
  const [frequency, setFrequency] = useState(middle(frequency_from_hz, frequency_to_hz));
  const [allowed, setAllowed] = useState("");
  const [env, setEnv] = useState<Envelope | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const limit = Number(allowed);
  const given = {
    ...(part === "." ? {} : { workspace_dir: part }),
    ...(allowed.trim() !== "" && limit > 0 ? { allowed_rise_k: limit } : {}),
  };
  const attempt = async (what: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    setJobId(null);
    try {
      await what();
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  const ask = () =>
    attempt(async () => {
      setEnv(
        await api.invoke(PREDICT_HEATING, { ...given, loads: askedHeating(strain, frequency, map.within), mode: "fast" }, false),
      );
      for (const k of ["session", "project", "runs"]) void qc.invalidateQueries({ queryKey: [k] });
    });
  const solve = () =>
    attempt(async () => {
      const load = { name: "this load", peak_strain: strain, frequency_hz: frequency };
      const job = await api.submitJob(PREDICT_HEATING, { ...given, loads: [load], mode: "exact" }, false);
      setEnv(null);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    });

  const answers = env?.ok ? (env.result as unknown as HeatingAnswers) : null;
  return (
    <Card>
      <div className="stack">
        <p className="muted">
          Peak temperature rise within ± {percent(map.quantities.peak_temperature_rise_k ?? 0)} of the solver, for{" "}
          {percent(map.coverage)} of loads with {percent(map.confidence)} confidence. Measured on {map.test_runs} runs of{" "}
          {String(map.setup.cycles)} load {map.setup.cycles === 1 ? "cycle" : "cycles"} along {String(map.setup.axis)}.
        </p>
        <BandChecks part={part} of="self_heating" bandsSha={map.map_sha256} />
        <div className="grid grid-3">
          <LogSlider
            label="Peak strain"
            shown={percent(strain)}
            from={strain_from}
            to={strain_to}
            value={strain}
            onChange={setStrain}
          />
          <LogSlider
            label="Frequency"
            shown={`${formatNumber(frequency)} Hz`}
            from={frequency_from_hz}
            to={frequency_to_hz}
            value={frequency}
            onChange={setFrequency}
          />
          <label className="stack" style={{ gap: 4 }}>
            <span>Allowed temperature rise (K), optional</span>
            <input type="number" min={0} step="any" value={allowed} onChange={(e) => setAllowed(e.target.value)} />
          </label>
        </div>
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void ask()}>
            Show how warm it gets
          </Button>
          <Button disabled={busy} onClick={() => void solve()}>
            Solve this load with FEM
          </Button>
          <CostChip cost="SOLVER_ORACLE" />
          {busy ? <Spinner label="Answering" /> : null}
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {answers ? <HeatingAnswersResult result={answers} version={env?.receipt_sha256 ?? undefined} /> : null}
        {env ? <ResultView env={env} /> : null}
        {jobId ? (
          <JobCard
            jobId={jobId}
            renderResult={(e) => (e.ok ? <HeatingAnswersResult result={e.result} version={jobId} /> : null)}
          />
        ) : null}
      </div>
    </Card>
  );
}

const ONE_LOAD = ["peak_strain", "frequency_hz", "closure_tolerance"];

/** The form that makes the map, with the material and the cycles of the last such run of the part. */
function MakeMap({ workspace }: { workspace: Record<string, unknown> }) {
  const runs = useRuns();
  if (runs.isLoading) return <Spinner />;
  const last = runs.data?.runs.find(
    (r) =>
      (r.capability === SELF_HEATING_CAPABILITY || r.capability === MAP_HEATING) &&
      (r.arguments.workspace_dir ?? workspace.workspace_dir) === workspace.workspace_dir,
  );
  return (
    <CapabilityTool
      capability={MAP_HEATING}
      title="Map how warm your part gets"
      intro={
        <p>
          For a rubber or polymer part that is loaded again and again. The solver follows it through its load cycles for
          some peak strains and frequencies, and tests the map on others. From then on it says how warm any load in
          between makes the part in about a second, with an error band. A dry run says how many runs that takes.
          {last ? " The material and the cycles are those of your last run." : ""}
        </p>
      }
      initial={{ ...without(last?.arguments ?? {}, ONE_LOAD), ...workspace }}
      runLabel="Make the map"
      view={(result) => <HeatingMapResult result={result} />}
    />
  );
}

/** How warm the project's part gets under repeated load, at once, once its map is made. */
export function HeatLoads() {
  return (
    <PartSection
      id="part-heating"
      title="How warm your part gets"
      queryKey="heating-map"
      read={heatingMap}
      ask={(part, map) => <TryHeating part={part} map={map} />}
      again="Make another map"
      prepare={(workspace) => <MakeMap workspace={workspace} />}
    />
  );
}
