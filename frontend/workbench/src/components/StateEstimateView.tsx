import { Button, Card, EpistemicBanner, Stat } from "../kit";
import { formatNumber } from "../lib/run";
import { type StateEstimate, downloadText, toCsv } from "../lib/robotics";
import { MultiLineChart } from "./MultiLineChart";

const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;

/** A walk's sensors and the state estimate from them: how far would the robot itself know where it is. */
export function StateEstimateView({ estimate, feet }: { estimate: StateEstimate; feet: string[] }) {
  const s = estimate.series;
  const sensors = estimate.sensors;
  const bag = estimate.ros2_bag;
  const where = bag?.path ?? bag?.directory;
  return (
    <section className="stack" aria-label="What the robot's own sensors tell it">
      <h4 style={{ margin: 0 }}>What the robot&apos;s own sensors tell it</h4>
      <p className="muted" style={{ margin: 0 }}>
        An IMU in {estimate.imu_link}, {sensors.encoder_bits}-bit joint encoders and a force/torque sensor at each ankle, read{" "}
        {formatNumber(sensors.rate_hz)} times a second. The estimator turns them into the pelvis pose and velocity: an
        orientation filter on the gyro and the gravity the accelerometer sees, and leg odometry from the feet that the ankle
        sensors say are down.
      </p>
      <div className="grid grid-3">
        <Card>
          <Stat
            label="Tilt estimate off"
            value={<span className="mono">{`${formatNumber(estimate.orientation.peak_tilt_error_deg)} deg`}</span>}
            hint={`at most; ${formatNumber(estimate.orientation.rms_tilt_error_deg)} deg on average. Heading drifted ${formatNumber(estimate.orientation.final_yaw_error_deg)} deg: nothing corrects the gyro about the vertical`}
          />
        </Card>
        <Card>
          <Stat
            label="Pelvis position off"
            value={<span className="mono">{`${formatNumber(estimate.position.peak_error_mm)} mm`}</span>}
            hint={`at most; at the end ${formatNumber(estimate.position.final_error_xy_mm)} mm along the floor and ${formatNumber(estimate.position.final_error_z_mm)} mm in height`}
          />
        </Card>
        <Card>
          <Stat
            label="Distance it thinks it walked"
            value={<span className="mono">{`${formatNumber(estimate.position.estimated_travel_mm)} mm`}</span>}
            hint={`the pelvis really moved ${formatNumber(estimate.position.true_travel_mm)} mm; velocity off by ${formatNumber(estimate.velocity.rms_error_mm_s)} mm/s on average`}
          />
        </Card>
        <Card>
          <Stat
            label="Foot contact read right"
            value={<span className="mono">{pct(estimate.contact.agreement)}</span>}
            hint={`of the steps; a foot counts as down above ${formatNumber(estimate.contact.threshold_n)} N on its ankle sensor (${formatNumber(sensors.contact_threshold_fraction * 100)}% of the weight)`}
          />
        </Card>
        <Card>
          <Stat
            label="IMU"
            value={<span className="mono">{`${formatNumber(sensors.gyro_noise_deg_s)} deg/s, ${formatNumber(sensors.accel_noise_m_s2)} m/s²`}</span>}
            hint={`noise of the gyro and the accelerometer per reading; biases up to ${formatNumber(sensors.gyro_bias_deg_s)} deg/s and ${formatNumber(sensors.accel_bias_m_s2)} m/s² (seed ${sensors.seed})`}
          />
        </Card>
        <Card>
          <Stat
            label="Ankle force/torque"
            value={<span className="mono">{`${formatNumber(sensors.ft_force_noise_n)} N, ${formatNumber(sensors.ft_torque_noise_nm)} N·m`}</span>}
            hint={`noise per reading, on ${estimate.ft_links.join(" and ")}`}
          />
        </Card>
      </div>
      <MultiLineChart
        ariaLabel="How far the estimated pelvis position is from the true one over time"
        x={s.time_s}
        xLabel="Time (s)"
        yLabel="Estimate off the truth (mm)"
        series={[{ label: "Pelvis position", y: s.position_error_mm, color: "var(--chart-3)" }]}
      />
      <MultiLineChart
        ariaLabel="How far the estimated tilt of the pelvis is from the true one over time"
        x={s.time_s}
        xLabel="Time (s)"
        yLabel="Tilt estimate off the truth (deg)"
        series={[{ label: "Pelvis tilt", y: s.tilt_error_deg, color: "var(--chart-1)" }]}
      />
      {bag ? (
        <p className="muted" style={{ margin: 0 }}>
          Saved as a ROS 2 bag in <span className="mono">{where}</span> ({bag.format}): {formatNumber(bag.messages)} messages
          over {formatNumber(bag.duration_s)} s on{" "}
          {bag.topics.map((topic, i) => (
            <span key={topic.name}>
              {i > 0 ? ", " : ""}
              <span className="mono">{topic.name}</span>
            </span>
          ))}
          . Replay it with <span className="mono">{`ros2 bag play ${where}`}</span> or open it in Foxglove or PlotJuggler.
        </p>
      ) : null}
      <div className="row">
        <Button
          variant="tertiary"
          onClick={() =>
            downloadText(
              "state_estimate.csv",
              toCsv([
                { header: "t_s", values: s.time_s },
                ...["x", "y", "z"].map((axis, k) => ({
                  header: `true_${axis}_mm`,
                  values: s.true_base_mm.map((row) => row[k] ?? 0),
                })),
                ...["x", "y", "z"].map((axis, k) => ({
                  header: `estimated_${axis}_mm`,
                  values: s.estimated_base_mm.map((row) => row[k] ?? 0),
                })),
                { header: "tilt_error_deg", values: s.tilt_error_deg },
                ...feet.map((foot, k) => ({
                  header: `${foot}_ankle_fz_n`,
                  values: s.foot_force_n.map((row) => row[k] ?? 0),
                })),
              ]),
            )
          }
        >
          Download the estimate as CSV
        </Button>
      </div>
      <EpistemicBanner>{estimate.scope}</EpistemicBanner>
    </section>
  );
}
