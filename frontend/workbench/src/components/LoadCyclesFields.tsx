import type { LoadCyclesDoc } from "../api/types";
import { cyclesText, newCycles, type AlloyFamily, type CurveSource, type CyclesDraft } from "../lib/loadCycles";
import { formatNumber } from "../lib/run";

const num = (v: string): number => (v.trim() === "" ? Number.NaN : Number(v));

/** Load ratios with a plain meaning. Anything else is a number of its own. */
const COMES_BACK: Record<string, string> = {
  "0": "It goes away and comes back",
  "-1": "It turns around",
};

function NumberField({
  label,
  value,
  onChange,
  hint,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  hint?: string;
}) {
  return (
    <label className="stack" style={{ gap: 4 }}>
      <span className="muted">{label}</span>
      <input
        type="number"
        aria-label={label}
        step="any"
        value={Number.isFinite(value) ? value : ""}
        onChange={(e) => onChange(num(e.target.value))}
      />
      {hint ? <span className="muted">{hint}</span> : null}
    </label>
  );
}

/**
 * How often the load comes. A load that comes again and again breaks a part at a stress that it carries once, so
 * the check, the ranking and the design steps then hold the peak stress below what the material takes that often.
 */
export function LoadCyclesFields({
  value,
  onChange,
  typical,
  saved,
}: {
  value: CyclesDraft | null;
  onChange: (next: CyclesDraft | null) => void;
  /** Whether the material brings an S-N curve of its own. */
  typical: boolean;
  /** What the saved brief works out to, while nothing was changed since. */
  saved?: LoadCyclesDoc;
}) {
  const set = (patch: Partial<CyclesDraft>) => value && onChange({ ...value, ...patch });
  const ownRatio = value !== null && !(String(value.ratio) in COMES_BACK);
  return (
    <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0, gap: 8 }}>
      <legend className="eyebrow" style={{ padding: "0 0 8px" }}>
        How often the load comes
      </legend>
      <div className="grid grid-3">
        <label className="stack" style={{ gap: 4 }}>
          <span className="muted">The load comes</span>
          <select
            aria-label="The load comes"
            value={value ? "again" : "once"}
            onChange={(e) => onChange(e.target.value === "again" ? newCycles(typical ? "typical" : "tensile") : null)}
          >
            <option value="once">A few times</option>
            <option value="again">Again and again</option>
          </select>
        </label>
        {value ? (
          <>
            <NumberField
              label="Load cycles it has to take"
              value={value.planned}
              onChange={(planned) => set({ planned })}
              hint={value.planned >= 1e4 ? cyclesText(value.planned, 4) : undefined}
            />
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Between two of them</span>
              <select
                aria-label="Between two of them"
                value={ownRatio ? "own" : String(value.ratio)}
                onChange={(e) => set({ ratio: e.target.value === "own" ? 0.1 : Number(e.target.value) })}
              >
                {Object.entries(COMES_BACK).map(([ratio, says]) => (
                  <option key={ratio} value={ratio}>
                    {says}
                  </option>
                ))}
                <option value="own">A part of it stays</option>
              </select>
            </label>
            {ownRatio ? (
              <NumberField label="Lowest load over the highest" value={value.ratio} onChange={(ratio) => set({ ratio })} />
            ) : null}
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">S-N curve of the material</span>
              <select
                aria-label="S-N curve of the material"
                value={value.curve}
                onChange={(e) => set({ curve: e.target.value as CurveSource })}
              >
                {typical ? <option value="typical">Typical for this material</option> : null}
                <option value="tensile">Estimated from the tensile strength</option>
                <option value="datasheet">From a datasheet</option>
              </select>
            </label>
            {value.curve === "tensile" ? (
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Metal</span>
                <select aria-label="Metal" value={value.family} onChange={(e) => set({ family: e.target.value as AlloyFamily })}>
                  <option value="steel">Steel</option>
                  <option value="aluminium">Aluminium</option>
                  <option value="titanium">Titanium</option>
                </select>
              </label>
            ) : null}
            {value.curve !== "typical" ? (
              <NumberField label="Tensile strength (MPa)" value={value.tensile} onChange={(tensile) => set({ tensile })} />
            ) : null}
            {value.curve === "datasheet" ? (
              <>
                <NumberField
                  label="Coefficient of the S-N curve (MPa)"
                  value={value.coefficient}
                  onChange={(coefficient) => set({ coefficient })}
                  hint="stress amplitude = coefficient × (2 N)^exponent"
                />
                <NumberField label="Exponent of the S-N curve" value={value.exponent} onChange={(exponent) => set({ exponent })} hint="such as -0.09" />
              </>
            ) : null}
            {value.curve !== "typical" ? (
              <NumberField label="Endurance limit (MPa), if it has one" value={value.endurance} onChange={(endurance) => set({ endurance })} />
            ) : null}
          </>
        ) : null}
      </div>
      {value ? (
        <span className="muted">
          {saved
            ? `Saved: this material takes ${formatNumber(saved.bearable_mpa)} MPa for ${cyclesText(saved.planned_cycles, 4)} load cycles, until a crack starts. `
            : null}
          The part check, the ranking and the design steps hold the peak stress below what the material takes this
          often. An S-N curve is that of smooth test bars, so a rough, welded or corroded surface lasts much less.
        </span>
      ) : null}
    </fieldset>
  );
}
