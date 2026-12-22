import { api } from "../api/client";
import { Button, Card, EpistemicBanner, ReceiptChip, Stat, StatusBadge } from "../kit";
import {
  type ContactCheck,
  type ContactRow,
  type EffectiveMass,
  type PadDesign,
  type Verdict,
  VERDICT_TEXT,
  ZONE_POINTS,
  type ZoneId,
  changeText,
  rowVerdict,
  verdictTone,
  zoneVerdicts,
} from "../lib/contactSafety";
import { formatNumber } from "../lib/run";
import { RobotStepLink } from "./RobotStepLink";

const vec = (v: number[]) => v.map((x) => formatNumber(x)).join(", ");
const speed = (mm: number, lowerBound: boolean) => `${lowerBound ? "at least " : ""}${formatNumber(mm)} mm/s`;

/** The mass a person would feel at the tool, at this pose and along this direction. */
export function EffectiveMassView({ result }: { result: EffectiveMass }) {
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>Effective mass at {result.tool_link}</h3>
          <StatusBadge tone="unverified">rigid-body model, joints free</StatusBadge>
        </div>
        <div className="grid grid-3">
          <Stat label="Effective mass" value={`${formatNumber(result.effective_mass_kg)} kg`} hint="along the direction" />
          <Stat label="Direction" value={vec(result.direction)} hint="robot base frame" />
          <Stat label="Payload" value={`${formatNumber(result.payload_kg)} kg`} hint={result.mounted_parts.length ? "plus the mounted part" : undefined} />
        </div>
        <p className="muted">
          Joint positions <span className="mono">{result.joint_positions.map((q, i) => `${formatNumber(q)} ${result.joint_units[i] ?? ""}`).join(", ")}</span>.
          The contact check in the next step uses this mass when you give it these joint positions.
        </p>
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

const MARK_LABEL: Record<Verdict, string> = { pass: "within", fail: "over", beyond_solved_range: "open" };

/** The contact face seen from the person, with each zone checked and how it fared. */
export function FaceMap({
  axes,
  size,
  edgeRadius,
  verdicts,
  label,
}: {
  axes: string[];
  size: number[];
  edgeRadius: number;
  verdicts: Partial<Record<ZoneId, Verdict>>;
  label: string;
}) {
  const [a, b] = [Math.max(size[0] ?? 1, 1e-9), Math.max(size[1] ?? 1, 1e-9)];
  const scale = 240 / Math.max(a, b);
  const w = a * scale;
  const h = b * scale;
  const pad = 36;
  const r = Math.min(edgeRadius * scale, w / 2, h / 2);
  return (
    <svg role="img" aria-label={label} viewBox={`0 0 ${w + 2 * pad} ${h + 2 * pad}`} style={{ maxWidth: 360, width: "100%", height: "auto" }}>
      <rect x={pad} y={pad} width={w} height={h} rx={r} ry={r} fill="var(--surface-2)" stroke="var(--hairline)" />
      <text x={pad + w / 2} y={pad + h + 26} textAnchor="middle" className="mono" fill="var(--ink-subtle)" fontSize={11}>
        {axes[0]} → {formatNumber(a)} mm
      </text>
      <text
        x={pad - 22}
        y={pad + h / 2}
        textAnchor="middle"
        className="mono"
        fill="var(--ink-subtle)"
        fontSize={11}
        transform={`rotate(-90 ${pad - 22} ${pad + h / 2})`}
      >
        {axes[1]} → {formatNumber(b)} mm
      </text>
      {(Object.entries(verdicts) as [ZoneId, Verdict][]).flatMap(([zone, v]) =>
        ZONE_POINTS[zone].map(([fa, fb], i) => {
          const x = pad + fa * w;
          const y = pad + (1 - fb) * h;
          const color = v === "fail" ? "var(--danger)" : v === "pass" ? "var(--success)" : "var(--warning)";
          return (
            <g key={`${zone}-${i}`}>
              <title>{`${zone.replace("_", " ")}: ${VERDICT_TEXT[v]}`}</title>
              {v === "fail" ? (
                <path d={`M${x - 6} ${y - 6} L${x + 6} ${y + 6} M${x + 6} ${y - 6} L${x - 6} ${y + 6}`} stroke={color} strokeWidth={2.5} />
              ) : (
                <circle cx={x} cy={y} r={6} fill={v === "pass" ? color : "none"} stroke={color} strokeWidth={2} />
              )}
              <text x={x} y={y - 10} textAnchor="middle" fontSize={10} fill="var(--ink-muted)">
                {MARK_LABEL[v]}
              </text>
            </g>
          );
        }),
      )}
    </svg>
  );
}

function CaseCell({ value, limit, unit, extrapolated }: { value: number; limit: number; unit: string; extrapolated: boolean }) {
  return (
    <span className="mono" title={extrapolated ? "read beyond the deepest converged press" : undefined}>
      {formatNumber(value)} / {formatNumber(limit)} {unit}
      {extrapolated ? " *" : ""}
    </span>
  );
}

function RowsTable({ rows, label }: { rows: ContactRow[]; label: string }) {
  const clamp = rows.some((r) => r.quasi_static !== undefined);
  return (
    <table className="table" aria-label={label}>
      <thead>
        <tr>
          <th>Where on the face</th>
          <th>Body region</th>
          <th>Collision force</th>
          <th>Collision pressure</th>
          {clamp ? <th>Clamping pressure</th> : null}
          <th>Highest safe speed</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => {
          const v = rowVerdict(r);
          return (
            <tr key={`${r.position}-${r.region}`}>
              <td>{r.position}</td>
              <td>{r.region}</td>
              <td>
                <CaseCell value={r.transient.peak_force_n} limit={r.transient.force_limit_n} unit="N" extrapolated={r.transient.extrapolated} />
              </td>
              <td>
                <CaseCell
                  value={r.transient.peak_pressure_n_per_cm2}
                  limit={r.transient.pressure_limit_n_per_cm2}
                  unit="N/cm²"
                  extrapolated={r.transient.extrapolated}
                />
              </td>
              {clamp ? (
                <td>
                  {r.quasi_static ? (
                    <CaseCell
                      value={r.quasi_static.peak_pressure_n_per_cm2}
                      limit={r.quasi_static.pressure_limit_n_per_cm2}
                      unit="N/cm²"
                      extrapolated={r.quasi_static.extrapolated}
                    />
                  ) : null}
                </td>
              ) : null}
              <td className="mono" title={`limited by ${r.limited_by}`}>
                {speed(r.max_speed_mm_s, r.max_speed_is_lower_bound)}
              </td>
              <td>
                <StatusBadge tone={verdictTone(v)}>{VERDICT_TEXT[v]}</StatusBadge>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function Remaining({ items }: { items: string[] }) {
  return (
    <div className="stack" style={{ gap: 4 }}>
      <span className="eyebrow">Still to measure on the real cell</span>
      <ul style={{ margin: 0 }}>
        {items.map((m) => (
          <li key={m}>{m}</li>
        ))}
      </ul>
    </div>
  );
}

/** Per body region and zone of the face: the collision and clamping force and pressure against the limits. */
export function ContactCheckView({ result }: { result: ContactCheck }) {
  const verdicts = zoneVerdicts(result.rows, result.zones);
  const col = result.collision;
  const tool = result.tool;
  const extrapolated = result.rows.some((r) => r.transient.extrapolated || r.quasi_static?.extrapolated);
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>
            Contact on face <span className="mono">{result.face.tag}</span>
          </h3>
          <StatusBadge tone={verdictTone(result.verdict)}>{VERDICT_TEXT[result.verdict]}</StatusBadge>
          <StatusBadge tone="unverified">numerical pre-check, not a measurement</StatusBadge>
        </div>
        <p className="muted">
          The face, <span className="mono">{vec(tool.size_mm)} mm</span> with edges of{" "}
          <span className="mono">{formatNumber(tool.edge_radius_mm)} mm</span>
          {tool.pad ? (
            <>
              {" "}
              and a pad <span className="mono">{formatNumber(tool.pad.thickness_mm)} mm</span> thick of{" "}
              <span className="mono">{formatNumber(tool.pad.youngs_modulus_mpa)} MPa</span>
            </>
          ) : null}
          , taken as rigid and pressed squarely into each body region&apos;s soft layer. Collision at{" "}
          <span className="mono">{formatNumber(col.speed_mm_s)} mm/s</span> with a robot effective mass of{" "}
          <span className="mono">{formatNumber(col.robot_effective_mass_kg)} kg</span> (
          {col.robot_mass_from.from === "robot" ? `from ${col.robot_mass_from.robot_file ?? "the robot"}` : "as given"})
          {col.clamp_force_n !== null ? (
            <>
              , clamping at <span className="mono">{formatNumber(col.clamp_force_n)} N</span>
            </>
          ) : null}
          . {result.fem_solves} FEM solves.
        </p>
        <div className="grid grid-2">
          <FaceMap
            axes={result.face.in_plane_axes}
            size={result.face.size_mm}
            edgeRadius={tool.edge_radius_mm}
            verdicts={verdicts}
            label={`Face ${result.face.tag}: ${(Object.entries(verdicts) as [ZoneId, Verdict][])
              .map(([z, v]) => `${result.zones[z]} ${VERDICT_TEXT[v]}`)
              .join("; ")}`}
          />
          <div className="stack">
            {Object.entries(result.summary).map(([name, s]) => {
              const region = result.body_regions.find((r) => r.name === name);
              return (
                <div key={name} className="stack" style={{ gap: 4 }}>
                  <div className="row">
                    <strong>{name}</strong>
                    <StatusBadge tone={verdictTone(s.verdict)}>{VERDICT_TEXT[s.verdict]}</StatusBadge>
                  </div>
                  <span className="muted">
                    Highest safe speed <span className="mono">{speed(s.max_speed_mm_s, s.max_speed_is_lower_bound)}</span>, set by the{" "}
                    {s.max_speed_position}.{" "}
                    {s.failing_positions.length ? `Over the limits at the ${s.failing_positions.join(", ")}.` : `Worst at the ${s.worst_position}.`}
                  </span>
                  {region ? (
                    <span className="muted">
                      Layer <span className="mono">{formatNumber(region.layer_thickness_mm)} mm</span> of{" "}
                      <span className="mono">{formatNumber(region.layer_youngs_modulus_mpa)} MPa</span> on{" "}
                      <span className="mono">{formatNumber(region.spring_constant_n_per_mm)} N/mm</span>. Limits from: {region.source}
                    </span>
                  ) : null}
                </div>
              );
            })}
          </div>
        </div>
        <RowsTable rows={result.rows} label="Force and pressure per zone of the face and body region" />
        {extrapolated ? (
          <p className="muted">* read beyond the deepest press that converged, so the verdict there is open unless a limit is already crossed.</p>
        ) : null}
        {result.unsolved.length ? (
          <div className="banner" role="alert">
            <span className="eyebrow">Not solved</span>
            <span>
              {result.unsolved.map((u) => `${u.region}: ${u.reason}`).join("; ")}.{" "}
              {result.unsolved.some((u) => u.out_of_time)
                ? `The time for one run ran out first: run this check again with only ${result.unsolved
                    .filter((u) => u.out_of_time)
                    .map((u) => u.region)
                    .join(", ")}.`
                : "A rounder edge or a lower press depth usually solves."}
            </span>
          </div>
        ) : null}
        <Remaining items={result.remaining_measurements} />
        <p className="muted">
          Next: <RobotStepLink capability="robotics.contact_pad_redesign">try rounder edges or a pad over this face</RobotStepLink>,
          starting with the region that fails worst.
        </p>
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
          <span className="chip mono" title={result.mesh_sha256}>
            mesh {result.mesh_sha256.slice(0, 12)}
          </span>
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}

/** The least change that passes (or the changes tried), and the pad's STEP file. */
export function PadDesignView({ result }: { result: PadDesign }) {
  const d = result.design;
  const step = result.step;
  const left = result.not_tried ?? [];
  const stopped = !d && Boolean(result.out_of_time);
  const slowest = d
    ? Object.values(d.summary).reduce<PadDesign["candidates_tried"][number]["summary"][string] | null>(
        (m, x) => (m === null || x.max_speed_mm_s < m.max_speed_mm_s ? x : m),
        null,
      )
    : null;
  return (
    <Card featured>
      <div className="stack">
        <div className="row">
          <h3 style={{ margin: 0 }}>{d ? changeText(d) : stopped ? "Search stopped at the time limit" : "No change passed"}</h3>
          <StatusBadge tone={d ? "ok" : stopped ? "unverified" : "refused"}>
            {d ? "within your limits" : stopped ? "not settled" : "over your limits"}
          </StatusBadge>
          <StatusBadge tone="unverified">numerical pre-check</StatusBadge>
        </div>
        {d ? (
          <div className="grid grid-3">
            <Stat label="Change" value={result.change === "pad" ? "add a pad" : "round the edges"} hint={changeText(d)} />
            <Stat
              label="Highest safe speed"
              value={slowest ? speed(slowest.max_speed_mm_s, slowest.max_speed_is_lower_bound) : "-"}
              hint={`it passes at ${formatNumber(result.speed_mm_s)} mm/s`}
            />
            <Stat label="FEM solves" value={result.fem_solves} hint={`${result.candidates_tried.length} changes tried`} />
          </div>
        ) : stopped ? (
          <div className="banner" role="status">
            <span className="eyebrow">Time limit</span>
            <span>
              {result.candidates_tried.length} {result.candidates_tried.length === 1 ? "change" : "changes"} tried so far, none within the
              limits; {left.length} still to try. Run this step again with the same settings and it goes on from here.
            </span>
          </div>
        ) : (
          <p className="muted">
            None of the {result.candidates_tried.length} changes tried stays within the limits at{" "}
            <span className="mono">{formatNumber(result.speed_mm_s)} mm/s</span>. Lower the speed, or try rounder edges, softer or thicker
            pads, or more candidates.
          </p>
        )}
        {d && result.change === "edge_radius" ? (
          <p className="muted">
            Round the edges of face <span className="mono">{result.face.tag}</span> to{" "}
            <span className="mono">{formatNumber(d.edge_radius_mm)} mm</span> in your CAD, then{" "}
            <RobotStepLink capability="robotics.contact_pressure_check">check the contact again</RobotStepLink> on the new part.
          </p>
        ) : null}
        {d && step ? (
          step.written && step.path ? (
            <div className="row">
              <Button variant="secondary" onClick={() => void api.downloadArtifact(step.path ?? "")}>
                Download the pad as STEP
              </Button>
              <span className="mono muted">
                {step.path}, {vec(result.face.size_mm)} mm along {result.face.in_plane_axes.join(", ")}, outer edges{" "}
                {formatNumber(step.edge_radius_mm ?? 0)} mm
              </span>
            </div>
          ) : (
            <div className="banner" role="status">
              <span className="eyebrow">No STEP file</span>
              <span>{step.reason}</span>
            </div>
          )
        ) : null}
        <table className="table" aria-label="Changes tried, least change first">
          <thead>
            <tr>
              <th>Change</th>
              <th>Regions solved</th>
              <th>Verdict</th>
            </tr>
          </thead>
          <tbody>
            {result.candidates_tried.map((c) => (
              <tr key={changeText(c)}>
                <td>
                  {changeText(c)}
                  {c.from_earlier_run ? <span className="muted"> (from the earlier run)</span> : null}
                </td>
                <td>{c.regions_checked.join(", ")}</td>
                <td>
                  {c.out_of_time && !c.passes ? (
                    <StatusBadge tone="unverified">cut short</StatusBadge>
                  ) : (
                    <StatusBadge tone={c.passes ? "ok" : "refused"}>{c.passes ? "passes" : "fails"}</StatusBadge>
                  )}
                </td>
              </tr>
            ))}
            {left.map((c) => (
              <tr key={`left-${changeText(c)}`}>
                <td>{changeText(c)}</td>
                <td className="muted">none yet</td>
                <td>
                  <StatusBadge tone="unverified">not tried yet</StatusBadge>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {d ? <RowsTable rows={d.rows} label="The chosen change per zone of the face and body region" /> : null}
        <Remaining items={result.remaining_measurements} />
        <div className="row">
          <ReceiptChip sha={result.receipt_sha256} />
        </div>
        <EpistemicBanner>{result.scope}</EpistemicBanner>
      </div>
    </Card>
  );
}
