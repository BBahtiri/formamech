import { useState } from "react";
import type { Envelope } from "../api/types";
import { Stat, Tabs } from "../kit";
import { cyclesText } from "../lib/loadCycles";
import { formatNumber } from "../lib/run";
import { CurveChart } from "./CurveChart";
import { PartFields } from "./PartFields";

const SCHEMA = "formamech.part-load-history-3d-v1";

interface RubberCycle {
  cycle: number;
  peak_displacement_mm: number;
  set_mm: number;
  energy_lost_n_mm: number;
  energy_lost_share: number;
}

/** What the project's judge of designs expected of the part that the solver broke. */
interface JudgedBreak {
  load_factor: number;
  low: number;
  high: number;
  within_band: boolean | null;
  started_mm_from_nearest_place: number | null;
}

type Finding = number | boolean | null | undefined | RubberCycle[] | JudgedBreak;

/** What the page reads from a `formamech.part-load-history-3d-v1` document. */
interface LoadHistoryDoc {
  schema: string;
  workspace_dir: string;
  meaning: string;
  findings: Record<string, Finding>;
  settings: Record<string, unknown>;
  warnings: string[];
  limits: string[];
  allowable_von_mises_mpa: number | null;
  total_load_n: number;
  history: Record<string, number[]>;
  states: { id: string; label: string; step: number; fields_npz: string }[];
  close_up?: { mesh: string; fields: Record<string, string>; cracks?: Record<string, string> };
  receipt_sha256: string;
}

type Item = { label: string; value: string; hint?: string | undefined };

interface View {
  stats: (doc: LoadHistoryDoc) => (Item | null)[];
  chart: (doc: LoadHistoryDoc) => Parameters<typeof CurveChart>[0];
  /** Field the viewer opens with. Default: the von Mises stress. */
  field?: string | ((doc: LoadHistoryDoc) => string);
}

const num = (doc: LoadHistoryDoc, name: string): number | null => {
  const v = doc.findings[name];
  return typeof v === "number" ? v : null;
};
const track = (doc: LoadHistoryDoc, name: string): number[] => doc.history[name] ?? [];

const item = (label: string, value: number | null, hint?: string): Item | null =>
  value === null ? null : { label, value: formatNumber(value), hint };

const stress = (doc: LoadHistoryDoc): Item | null =>
  item(
    "Largest stress (MPa)",
    num(doc, "peak_von_mises_mpa"),
    doc.allowable_von_mises_mpa === null ? undefined : `your brief allows ${formatNumber(doc.allowable_von_mises_mpa)} MPa`,
  );

const yieldHint = (doc: LoadHistoryDoc): string | undefined =>
  typeof doc.settings["yield_stress_mpa"] === "number"
    ? `yield stress ${formatNumber(doc.settings["yield_stress_mpa"])} MPa, ${String(doc.settings["yield_stress_source"])}`
    : undefined;

/** Whether another part of the project was pressed in, not a rigid tool. */
const byPart = (doc: LoadHistoryDoc): boolean => doc.settings["tool_shape"] === "part";

/** The stress of both parts, each with what its own brief allows. */
const stressOfBoth = (doc: LoadHistoryDoc): Item | null => {
  const allowed = doc.settings["tool_part_allowable_von_mises_mpa"];
  const other = `${formatNumber(num(doc, "other_part_peak_von_mises_mpa") ?? 0)} MPa in the other part`;
  const own = stress(doc);
  return own && {
    ...own,
    label: "Largest stress in your part (MPa)",
    hint: [own.hint, typeof allowed === "number" ? `${other}, its brief allows ${formatNumber(allowed)} MPa` : other]
      .filter(Boolean)
      .join("; "),
  };
};

const percent = (share: number | null): string => (share === null ? "" : `${formatNumber(100 * share)} %`);

const plan = (doc: LoadHistoryDoc): string | undefined => {
  const wanted = doc.settings["planned_cycles"];
  if (typeof wanted !== "number") return undefined;
  const takes = doc.findings["takes_planned_cycles"];
  if (typeof takes !== "boolean") return `planned: ${cyclesText(wanted)}, not decided`;
  return `${takes ? "enough" : "not enough"} for the ${cyclesText(wanted)} planned`;
};

const isRubber = (doc: LoadHistoryDoc): boolean => doc.settings["crack_model"] === "rubber";

/** Whether the metal was let to yield before it tears. */
const isDuctile = (doc: LoadHistoryDoc): boolean => doc.settings["crack_model"] === "ductile";

/** The estimate that the solve set out to confirm. */
const judged = (doc: LoadHistoryDoc): Item | null => {
  const said = doc.findings["judged"] as JudgedBreak | null | undefined;
  if (!said) return null;
  const away = said.started_mm_from_nearest_place;
  return item(
    "The judge of designs expected (times your load)",
    said.load_factor,
    [
      `${formatNumber(said.low)} to ${formatNumber(said.high)}`,
      said.within_band === null ? null : said.within_band ? "the solver confirms it" : "the solver disagrees",
      away === null ? null : `starts ${formatNumber(away)} mm from a place it named`,
    ]
      .filter(Boolean)
      .join("; "),
  );
};

const PATH_LABELS = { xLabel: "Travel of the loaded faces along the load (mm)", yLabel: "Load (N)", dots: true };

/** A load far above the curve would press it flat. */
const ownLoad = (doc: LoadHistoryDoc) =>
  doc.total_load_n < 2 * Math.max(...track(doc, "load_n"), 0) ? [{ y: doc.total_load_n, label: "your load" }] : [];

/** Metal that yields: what it carries at most, and when it tears, which need not be the same moment. */
const DUCTILE: View = {
  stats: (doc) => {
    const load = num(doc, "highest_load_n");
    const known = doc.findings["highest_load_known"] === true;
    const tears = num(doc, "tear_starts_movement_mm");
    return [
      item(
        known ? "Carries at most (times your load)" : "Carries at least (times your load)",
        num(doc, "highest_load_factor"),
        load === null ? undefined : `${formatNumber(load)} N`,
      ),
      item("Begins to yield at (times your load)", num(doc, "yield_load_factor"), yieldHint(doc)),
      item("Movement at the highest load (mm)", num(doc, "movement_at_highest_load_mm"), "of the loaded faces, along the load"),
      item("Tears after a movement of (mm)", tears, `at ${formatNumber(num(doc, "tear_starts_load_factor") ?? 0)} times your load`) ??
        (load === null ? null : { label: "Tears after a movement of (mm)", value: "Not torn so far" }),
    ];
  },
  chart: (doc) => {
    const x = track(doc, "load_displacement_mm");
    const y = track(doc, "load_n");
    const peak = y.indexOf(Math.max(...y));
    const tears = num(doc, "tear_starts_movement_mm");
    const torn = tears === null ? -1 : x.findIndex((v) => v >= tears * (1 - 1e-9));
    const known = doc.findings["highest_load_known"] === true && peak >= 0;
    return {
      ...PATH_LABELS,
      x,
      y,
      label: "Load against travel until the part tears. Every dot is a solved step.",
      points: [
        ...(known && peak !== torn ? [{ x: x[peak] ?? 0, y: y[peak] ?? 0, label: "most" }] : []),
        ...(torn >= 0 ? [{ x: x[torn] ?? 0, y: y[torn] ?? 0, label: "tears" }] : []),
      ],
      levels: ownLoad(doc),
    };
  },
};

const VIEWS: Record<string, View> = {
  "multiphysics.solve_stateful_j2_3d": {
    field: "nodal_plastic_strain",
    stats: (doc) => [
      item("Begins to yield at (times your load)", num(doc, "yield_load_factor"), yieldHint(doc)),
      item("Stays bent by (mm)", num(doc, "permanent_displacement_mm"), `${formatNumber(num(doc, "displacement_under_load_mm") ?? 0)} mm under the load`),
      { label: "Largest plastic strain", value: percent(num(doc, "largest_plastic_strain")) },
    ],
    chart: (doc) => ({
      x: track(doc, "load_displacement_mm"),
      y: track(doc, "load_n"),
      xLabel: "Travel of the loaded faces along the load (mm)",
      yLabel: "Load (N)",
      label: "Load against travel, loading and unloading",
      levels: [{ y: doc.total_load_n, label: "your load" }],
    }),
  },
  "multiphysics.solve_phase_field_fracture_3d": {
    // Metal has no damage at its highest load, only less and less to give.
    field: (doc) => (isDuctile(doc) ? "nodal_ductility_used" : "nodal_damage"),
    stats: (doc) => {
      if (isDuctile(doc)) return DUCTILE.stats(doc);
      const load = num(doc, "highest_load_n");
      const known = doc.findings["highest_load_known"] === true;
      const area = num(doc, "crack_area_mm2");
      const rubber = isRubber(doc);
      const goes = rubber ? "tears" : "breaks";
      return [
        item(
          known ? `${rubber ? "The cut tears on" : "Breaks"} at (times your load)` : "Holds at least (times your load)",
          num(doc, "highest_load_factor"),
          load === null ? undefined : `${formatNumber(load)} N`,
        ),
        rubber ? item("Movement at that load (mm)", num(doc, "movement_at_highest_load_mm"), "of the loaded faces, along the load") : null,
        known
          ? doc.findings["breaks_suddenly"] === true
            ? { label: `How it ${goes}`, value: "At once", hint: "the crack runs even if nothing moves the part further" }
            : { label: `How it ${goes}`, value: "Bit by bit", hint: "the crack goes only as far as the part is moved" }
          : null,
        judged(doc),
        area ? item("Cracked area (mm²)", area, `took ${formatNumber(num(doc, "energy_taken_n_mm") ?? 0)} N·mm`) : null,
      ];
    },
    chart: (doc) => {
      if (isDuctile(doc)) return DUCTILE.chart(doc);
      const x = track(doc, "load_displacement_mm");
      const y = track(doc, "load_n");
      const peak = y.indexOf(Math.max(...y));
      const known = doc.findings["highest_load_known"] === true;
      return {
        ...PATH_LABELS,
        x,
        y,
        label: "Load against travel until the part breaks. Every dot is a solved step.",
        points: known && peak >= 0 ? [{ x: x[peak] ?? 0, y: y[peak] ?? 0, label: isRubber(doc) ? "tears on" : "breaks" }] : [],
        levels: ownLoad(doc),
      };
    },
  },
  "multiphysics.solve_fatigue_life_3d": {
    field: "nodal_damage",
    stats: (doc) => {
      const start = num(doc, "cycles_until_crack");
      const through = num(doc, "cycles_until_through_wall");
      const total = num(doc, "cycles_to_break");
      const area = num(doc, "crack_area_before_breaking_mm2") ?? num(doc, "crack_area_mm2");
      return [
        start === null ? null : { label: "Until a crack starts (load cycles)", value: cyclesText(start), hint: `${formatNumber(num(doc, "stress_at_start_mpa") ?? 0)} MPa where it starts` },
        doc.findings["never_breaks"] === true
          ? { label: "Until it breaks (load cycles)", value: "No limit found", hint: "by the data of this material" }
          : total !== null
            ? { label: "Until it breaks (load cycles)", value: cyclesText(total), hint: plan(doc) }
            : through !== null
              ? { label: "Until the crack is through (load cycles)", value: cyclesText(through), hint: plan(doc) }
              : { label: "Takes at least (load cycles)", value: cyclesText(num(doc, "cycles_solved") ?? start ?? 0), hint: plan(doc) },
        area ? item(total === null ? "Cracked area (mm²)" : "Cracked area when it breaks (mm²)", area) : null,
      ];
    },
    chart: (doc) => ({
      x: track(doc, "peak_cycles"),
      y: track(doc, "peak_crack_area_mm2"),
      xLabel: "Load cycles",
      yLabel: "Cracked area (mm²)",
      label: "Growth of the crack over the load cycles. Every dot is a solved step.",
      dots: true,
    }),
  },
  "fem.solve_follower_pressure_3d": {
    stats: (doc) => [
      item("Largest movement (mm)", num(doc, "max_displacement_mm")),
      item("If the pressure kept its direction (mm)", num(doc, "fixed_direction_displacement_mm")),
      stress(doc),
    ],
    chart: (doc) => ({
      x: track(doc, "max_displacement_mm"),
      y: track(doc, "load_factor"),
      xLabel: "Largest movement (mm)",
      yLabel: "Pressure (times yours)",
      label: "Pressure against the largest movement of the part",
    }),
  },
  "fem.solve_visco_hysteresis_3d": {
    stats: (doc) => {
      const cycles = doc.findings["cycles"];
      const table = Array.isArray(cycles) ? cycles : [];
      const first = table[0];
      const last = table[table.length - 1];
      if (!first || !last) return [stress(doc)];
      return [
        { label: "Work lost on the first load", value: percent(first.energy_lost_share), hint: `${formatNumber(first.energy_lost_n_mm)} N·mm` },
        { label: `Work lost on load ${last.cycle}`, value: percent(last.energy_lost_share), hint: `${formatNumber(last.energy_lost_n_mm)} N·mm` },
        item("Still out of shape at the end (mm)", last.set_mm, `${formatNumber(last.peak_displacement_mm)} mm under the last load`),
      ];
    },
    chart: (doc) => ({
      x: track(doc, "load_displacement_mm"),
      y: track(doc, "load_n"),
      xLabel: "Travel of the loaded faces along the load (mm)",
      yLabel: "Load (N)",
      label: "Load against travel over all cycles. The area inside a loop is the work lost.",
    }),
  },
  "fem.solve_sdf_contact_3d": {
    field: "nodal_contact_pressure_mpa",
    stats: (doc) => [
      item(byPart(doc) ? "Force between the parts (N)" : "Force of the tool (N)", num(doc, "tool_force_n"), `pressed in by ${formatNumber(num(doc, "tool_travel_mm") ?? 0)} mm`),
      item("Mean contact pressure (MPa)", num(doc, "mean_contact_pressure_mpa"), `on ${formatNumber(num(doc, "contact_area_mm2") ?? 0)} mm²`) ??
        item("Mean contact pressure, estimated (MPa)", num(doc, "estimated_contact_pressure_mpa"), "by formula: the elements are wider than the contact"),
      byPart(doc)
        ? (item("Dent that stays in your part (mm)", num(doc, "dent_mm"), `${formatNumber(num(doc, "other_part_dent_mm") ?? 0)} mm in the other part`) ??
          stressOfBoth(doc))
        : doc.settings["with_yielding"] === true
          ? item("Dent that stays (mm)", num(doc, "dent_mm"), yieldHint(doc))
          : stress(doc),
    ],
    chart: (doc) => ({
      x: track(doc, "tool_travel_mm"),
      y: track(doc, "tool_force_n"),
      xLabel: byPart(doc) ? "Travel of the other part after they touch (mm)" : "Travel of the tool after it touches (mm)",
      yLabel: byPart(doc) ? "Force between the parts (N)" : "Force of the tool (N)",
      label: byPart(doc) ? "Force between the parts against the travel of the other one" : "Force of the tool against its travel",
    }),
  },
  "multiphysics.solve_transient_dynamics_3d": {
    stats: (doc) => [
      item(
        "Largest movement (mm)",
        num(doc, "max_displacement_mm"),
        `after ${formatNumber(1000 * (num(doc, "time_of_max_displacement_s") ?? 0))} ms`,
      ),
      item("Counts as much as (times the slow load)", num(doc, "amplification"), `slowest natural frequency ${formatNumber(num(doc, "first_frequency_hz") ?? 0)} Hz`),
      stress(doc),
    ],
    chart: (doc) => {
      const slow = num(doc, "slow_load_displacement_mm");
      return {
        x: track(doc, "time_s").map((t) => 1000 * t),
        y: track(doc, "max_displacement_mm"),
        xLabel: "Time (ms)",
        yLabel: "Largest movement (mm)",
        label: "Largest movement of the part over time",
        levels: slow === null ? [] : [{ y: slow, label: "same load, slowly" }],
      };
    },
  },
};

/** What the close-up of two parts shows, by how the names of their faces begin. */
const SHOWN = [
  { faces: "part:", label: "Your part" },
  { faces: "pressed:", label: "The other part" },
  { faces: "", label: "Both parts" },
] as const;

function States({ doc, field }: { doc: LoadHistoryDoc; field?: string | undefined }) {
  const [chosen, setChosen] = useState<string | null>(null);
  // Where two parts touch, each hides the pressure on the other.
  const [faces, setFaces] = useState<string>(SHOWN[0].faces);
  const both = byPart(doc) && doc.close_up !== undefined;
  const state = doc.states.find((s) => s.id === chosen) ?? doc.states[0];
  if (!state) return null;
  const fields = (
    <PartFields
      key="part"
      workspace={doc.workspace_dir}
      file={doc.close_up?.fields[state.id] ?? state.fields_npz}
      mesh={doc.close_up?.mesh}
      version={doc.receipt_sha256}
      trueScale
      opensWith={field}
      onlyFaces={both ? faces : undefined}
      crack={doc.close_up?.cracks?.[state.id]}
    />
  );
  const view = both ? (
    <div className="stack">
      <label className="row">
        <span className="muted">Show</span>
        <select aria-label="Show" style={{ width: "auto" }} value={faces} onChange={(e) => setFaces(e.target.value)}>
          {SHOWN.map((s) => (
            <option key={s.label} value={s.faces}>
              {s.label}
            </option>
          ))}
        </select>
      </label>
      {fields}
    </div>
  ) : (
    fields
  );
  if (doc.states.length < 2) return view;
  return (
    <Tabs<string>
      label="Moment of the history"
      tabs={doc.states.map(({ id, label }) => ({ id, label }))}
      value={state.id}
      onChange={setChosen}
    >
      {view}
    </Tabs>
  );
}

/** What happened to the part when it was loaded past yield, put under pressure, cycled, pressed or hit. */
export function LoadHistoryResult({ env }: { env: Envelope }) {
  const view = VIEWS[env.capability];
  if (!env.ok || env.dry_run || !view || !env.result) return null;
  const doc = env.result as unknown as LoadHistoryDoc;
  if (doc.schema !== SCHEMA) return null;
  const chart = view.chart(doc);
  const stats = view.stats(doc).filter((s): s is Item => s !== null && s.value !== "");
  return (
    <div className="stack">
      <p style={{ margin: 0 }}>{doc.meaning}</p>
      {doc.warnings.length > 0 ? (
        <div className="banner" role="status">
          {doc.warnings.join(" ")}
        </div>
      ) : null}
      <div className="grid grid-3">
        {stats.map((s) => (
          <Stat key={s.label} label={s.label} value={s.value} {...(s.hint ? { hint: s.hint } : {})} />
        ))}
      </div>
      {chart.x.length > 1 ? <CurveChart {...chart} /> : null}
      <States doc={doc} field={typeof view.field === "function" ? view.field(doc) : view.field} />
      <details>
        <summary>What this leaves out</summary>
        <ul className="muted" style={{ marginBottom: 0 }}>
          {doc.limits.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}
