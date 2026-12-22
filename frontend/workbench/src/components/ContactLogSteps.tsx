import { useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import { isContactLogCheck } from "../lib/contactLog";
import type { FormPatch } from "../lib/robotSelection";
import { scrollToGroup } from "../lib/scrollToGroup";
import { CapabilityTool } from "./CapabilityTool";
import { ContactLogView } from "./ContactLogView";
import { WrenchTraceView, isWrenchTrace } from "./ControllerResults";

/** A contact log from a robot test or a simulator: look at it, then see whether it slipped or jammed. */
export function ContactLogSteps() {
  const { hash, key } = useLocation();
  const [log, setLog] = useState<FormPatch | null>(null);
  useEffect(() => scrollToGroup(hash.slice(1)), [hash, key]);
  return (
    <div className="stack">
      <CapabilityTool
        capability="robotics.import_wrench_trace"
        title="1. Import a contact log"
        intro={
          <>
            A CSV or JSON file with the columns t, fx, fy, fz and optionally tx, ty, tz, from a force sensor on the robot or
            as logged by MuJoCo, Newton, Genesis or ROS 2. Forces are in N. Torques are converted to N mm, so tell it the
            log&apos;s unit: the default multiplier of 1000 is for N m. The file is hashed, so the log you analysed can be told
            apart later.
          </>
        }
        example={{ kind: "wrench_trace", field: "input_path" }}
        initial={{ source_simulator: "mujoco", body_name: "end_effector", torque_unit_scale_to_n_mm: 1000 }}
        runLabel="Import the log"
        view={(r) =>
          isWrenchTrace(r) ? (
            <WrenchTraceView
              trace={r}
              onUse={() =>
                setLog((p) => ({
                  version: (p?.version ?? 0) + 1,
                  apply: (form) => ({ ...form, input_path: r.input_path ?? form["input_path"] }),
                }))
              }
            />
          ) : null
        }
      />
      <CapabilityTool
        capability="robotics.contact_log_check"
        patches={[log]}
        title="2. Did it slip or jam?"
        intro={
          <>
            Slip: the sideways force stays at the most that friction carries for that press. Give the friction between the
            two surfaces, or, for a finger with your own soft fingertip, switch that on. Jam: the loaded tool stands while
            its command moves on. That needs the tool&apos;s position in the log (columns x, y, z) and the commanded one
            (x_cmd, y_cmd, z_cmd), in metres unless you change the multiplier. If a sensor reads a force before anything
            touches, give the free time at the start.
          </>
        }
        example={{ kind: "wrench_trace", field: "input_path" }}
        initial={{ normal_axis: "auto" }}
        runLabel="Check the log"
        view={(r) => (isContactLogCheck(r) ? <ContactLogView check={r} /> : null)}
      />
    </div>
  );
}
