import { Link } from "react-router-dom";
import { Card } from "../kit";
import { ON_TEST_PIECE } from "../lib/runTarget";

export const SOFT_ROBOT_PHYSICS = [
  {
    capability: "fem.solve_tendon_continuum_3d",
    title: "Tendon-driven arm",
    detail: "Bends a cable-driven continuum backbone. Gives the tip position, tendon strokes and the strain a fibre sensor would read.",
  },
  {
    capability: "fem.solve_follower_pressure_3d",
    title: "Pneumatic actuator",
    detail: "Inflates a soft body where the pressure keeps pushing normal to the deforming surface.",
    testPiece: true,
  },
  {
    capability: "fem.solve_sdf_contact_3d",
    title: "Tactile contact",
    detail: "Presses an indenter into an elastomer and reads the force and slip at each sensing point.",
    testPiece: true,
  },
  {
    capability: "fem.solve_visco_hysteresis_3d",
    title: "Rate-dependent response",
    detail: "Soft-body loading with viscoelastic and Mullins softening, including the energy lost per cycle.",
    testPiece: true,
  },
] as const;

/** The soft-robot physics: they are analyses, so each card opens the Analysis page on that physics. */
export function SoftRobotCards() {
  return (
    <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))" }}>
      {SOFT_ROBOT_PHYSICS.map((p) => (
        <Card key={p.capability}>
          <div className="stack" style={{ gap: 6 }}>
            <strong>{p.title}</strong>
            <span className="muted">{p.detail}</span>
            <Link to={`/p/analysis?physics=${encodeURIComponent(p.capability)}${"testPiece" in p ? ON_TEST_PIECE : ""}`}>
              Open in Analysis
            </Link>
          </div>
        </Card>
      ))}
    </div>
  );
}
