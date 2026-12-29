import { humanize } from "./run";

/**
 * Plain names for capabilities, for people. The dotted capability name stays visible where an
 * engineer needs it (ledger, receipts, the capability view); everywhere else the Workbench speaks in
 * tasks. Anything not listed falls back to a readable form of its own name.
 */
export const ANALYSIS_TITLES: Record<string, string> = {
  "fem.solve_3d_solid": "Static stress, 3D solid",
  "fem.solve_linear_buckling_3d": "Linear buckling",
  "fem.solve_post_buckling_3d": "Buckling and snap-through",
  "fem.solve_shell_plate_3d": "Shell and plate bending",
  "fem.solve_timoshenko_beam_3d": "Beam",
  "fem.solve_sdf_contact_3d": "Contact with a tool or another part",
  "fem.solve_snap_3d": "Snap-through",
  "fem.solve_follower_pressure_3d": "Follower pressure",
  "fem.solve_tendon_continuum_3d": "Tendon-driven continuum",
  "fem.solve_visco_hysteresis_3d": "Rubber under repeated load",
  "multiphysics.solve_modal_3d": "Natural frequencies (modal)",
  "multiphysics.solve_thermo_mechanical_3d": "Thermo-mechanical",
  "multiphysics.solve_electro_thermal_3d": "Electro-thermal",
  "multiphysics.solve_transient_dynamics_3d": "Sudden load (dynamics)",
  "multiphysics.solve_phase_field_fracture_3d": "Breaking load and crack (phase field)",
  "multiphysics.solve_fatigue_life_3d": "Load cycles until it breaks (crack growth)",
  "multiphysics.solve_stateful_j2_3d": "Plasticity (past yield)",
  "multiphysics.solve_cyclic_self_heating_3d": "Cyclic self-heating",
  "multiphysics.evaluate_fatigue_rainflow": "Fatigue (rainflow)",
};

const OTHER_TITLES: Record<string, string> = {
  "active.recommend_physical_test": "Recommend the next physical test",
  "cad.connector_generate": "Generate a part from a CAD connector",
  "cad.generate_sample_2d": "Generate the 2D sample bracket",
  "cad.generate_sample_3d": "Generate a sample part",
  "cad.import_3d": "Import a CAD file",
  "cad.list_faces_3d": "List the faces of the part",
  "cad.parametric_3d_sample": "Sample a parametric part family",
  "cad.set_design_brief_3d": "State supports, loads and material",
  "cad.synthesize_brep_3d": "Build an exact CAD part",
  "certify.check_part_3d": "Check the part against its brief",
  "certify.check_revision_3d": "Check a new version of a part",
  "certify.evaluate_contract_3d": "See which requirements the part meets",
  "control.filter_rollout_cbf": "Contact safety filter",
  "control.mpc_track": "Track a target (MPC)",
  "control.robot_mpc_track": "Drive your robot with MPC",
  "control.robot_reach_clik": "Reach a target with your robot",
  "control.soft_finger_self_check": "Soft finger material self-check",
  "control.steer_tendon_arm_clik": "Steer a tendon arm",
  "control.tactile_slip_sweep": "Tactile slip sweep",
  "design.adopt_candidate_3d": "Adopt a design candidate",
  "design.adopt_judged_design_3d": "Make a judged design a part",
  "design.lighten_part_3d": "Lighten a part",
  "design.reshape_part_3d": "Reshape a part",
  "design.round_corners_3d": "Round the corners of a part",
  "design.rank_candidates_3d": "Rank design candidates",
  "export.c99_edge_runtime": "Put the surrogate on a controller (C99)",
  "export.fmu": "Export the surrogate as FMU",
  "export.humanoid_controller_c99": "Get the humanoid's controller as C code",
  "export.mujoco_compliance": "Export for MuJoCo",
  "export.robot_evidence_package": "Collect the evidence for your robot",
  "export.robot_model": "Export your robot to URDF, MJCF and USD",
  "export.ros2_robot_safety_package": "Generate a ROS 2 safety node",
  "export.ros2_safety_node": "Export a ROS 2 safety node interface",
  "export.umat": "Export the material as UMAT",
  "export.usd_3d": "Export to OpenUSD",
  "export.vtu_or_glb_3d": "Export the result for ParaView or glTF",
  "governance.continual_query_fallbacks": "Review FEM fallbacks",
  "governance.continual_run_cycle": "Run a qualification cycle",
  "governance.continual_status": "Qualification status",
  "governance.credibility_table_3d": "Show how credible the part check is",
  "governance.decide_reuse": "Decide: re-solve, retrain or adapt",
  "governance.fleet_submit_3d": "Submit a batch of solves",
  "governance.record_hitl_signoff": "Record an engineer sign-off",
  "governance.run_benchmarks_3d": "Run solver benchmarks",
  "governance.run_industry_benchmarks": "Run industry benchmarks",
  "governance.verify_credibility_passport": "Verify a credibility passport",
  "governance.verify_fmb_v2": "Verify a model bundle",
  "governance.verify_receipt": "Verify a receipt",
  "governance.verify_session_ledger": "Verify the audit trail",
  "identify.amortized_material": "Identify a material from measurements",
  "ingest.screen_cae_archive": "Screen a CAE archive",
  "materials.admit_neural_pann": "Admit a learned material",
  "optimize.ffd_shape_3d": "Reshape a sample block with a control cage",
  "optimize.topology_simp_3d": "Topology optimisation of a block",
  "robotics.design_joint_excitation": "Plan a run that reveals your robot's drives",
  "robotics.identify_joint_drives": "Fit your robot's drives to a logged run",
  "robotics.identify_motor_thermal": "Fit your robot's motors to a warm-up log",
  "robotics.motor_heat": "How long until a motor overheats",
  "robotics.simulate_motor_temperature_log": "Simulate a motor warm-up log",
  "robotics.contact_pad_redesign": "Find the least change that passes the contact check",
  "robotics.contact_pressure_check": "Pre-check contact force and pressure on a person",
  "robotics.import_robot": "Import your robot (URDF, MJCF)",
  "robotics.import_wrench_trace": "Import a contact log",
  "robotics.contact_log_check": "Check a contact log for slip and jams",
  "robotics.mount_part_on_robot": "Mount your part on the robot",
  "robotics.part_interface_stiffness": "Measure your part's stiffness",
  "robotics.part_life": "How long your part lasts on a walking robot",
  "robotics.part_life_used": "How much of its life your part has used",
  "robotics.working_limits": "How heavy and how fast your robot can work",
  "robotics.run_band": "How far the real robot may be off",
  "robotics.reduce_flexible_part": "Make your part a flexible body",
  "robotics.robot_effective_mass": "Effective mass of your robot at the tool",
  "robotics.fingertip_pad": "Put your own soft fingertip on the robot",
  "robotics.robot_grasp_check": "Check a grip with your robot",
  "robotics.sole_pad": "Give your humanoid soft soles",
  "control.humanoid_stand": "Stand your humanoid on its feet",
  "control.humanoid_walk": "Walk your humanoid",
  "robotics.robot_status": "Where your robot stands",
  "robotics.robot_pose": "Check a robot pose and payload",
  "robotics.rollout_newton": "Co-simulate with Newton",
  "robotics.simulate_joint_log": "Simulate a joint log with known drives",
  "surrogate.adapt_foundation_lora_3d": "Adapt the foundation surrogate",
  "surrogate.calibrate_bands_3d": "Calibrate the surrogate's error bands",
  "surrogate.calibrate_part_3d": "Get your part ready for quick answers",
  "surrogate.choose_method_3d": "Choose how to answer many loads",
  "surrogate.check_discretization_3d": "Check surrogate mesh sensitivity",
  "surrogate.recheck_bands_3d": "Check whether the error bands still hold",
  "surrogate.red_team_3d": "Try to break the surrogate (red team)",
  "surrogate.check_regime_guards_3d": "Check regime guards",
  "surrogate.estimate_archive_breakeven": "Estimate the break-even",
  "surrogate.inspect_bundle": "Inspect a surrogate bundle",
  "surrogate.judge_designs_3d": "Rank your designs by the load that breaks them",
  "surrogate.map_self_heating_3d": "Map how warm your part gets",
  "surrogate.predict_self_heating_3d": "How warm your part gets under a load",
  "surrogate.predict_parametric_3d": "Predict a new design",
  "surrogate.predict_part_3d": "Try other loads on your part",
  "surrogate.predict_verified": "Predict with a verified surrogate",
  "surrogate.qualify_parametric_3d": "Qualify a surrogate",
  "surrogate.teach_design_judge_3d": "Teach a judge for your designs",
  "surrogate.teach_solver_3d": "Teach the solver your part",
  "surrogate.train_parametric_3d": "Train a surrogate",
  "validate.check_outside_model_3d": "Check your model against the solver",
  "validate.discover_neural_femu": "Discover a material model (FEMU)",
  "validate.experimental_vv10": "Validate against experiments (V&V 10)",
  "validate.ground_surrogate_with_tests": "Ground the surrogate with tests",
  "validate.identify_constitutive_pano": "Identify tissue stiffness by palpation",
  "validate.list_reference_solvers": "List reference solvers",
  "validate.prepare_model_test_3d": "Write load cases for your model",
  "validate.qualify_external_picp": "Qualify an external model",
  "validate.select_reference_solver": "Choose the reference solver",
  "verify.surface_3d_scaling_benchmark": "Benchmark surrogate scaling",
};

/** `fem.solve_3d_solid` → `Static stress, 3D solid`. */
export function capabilityLabel(name: string): string {
  const known = ANALYSIS_TITLES[name] ?? OTHER_TITLES[name];
  if (known) return known;
  const tail = name.split(".").pop() ?? name;
  return humanize(tail.replace(/_3d$/, " (3D)").replace(/_2d$/, " (2D)"));
}

/** Where a capability is run in the Workbench: the Analysis picker for analyses, its section on a page, or its own form. */
export function capabilityHref(name: string): string {
  if (ANALYSIS_TITLES[name]) return `/p/analysis?physics=${encodeURIComponent(name)}`;
  if (name === "surrogate.teach_solver_3d") return "/p/surrogate#teach-solver";
  if (name === "surrogate.choose_method_3d") return "/p/surrogate#choose-method";
  if (name === "surrogate.judge_designs_3d" || name === "surrogate.teach_design_judge_3d") return "/p/surrogate#judge-designs";
  if (name === "surrogate.calibrate_part_3d" || name === "surrogate.predict_part_3d") return "/p/surrogate#part-loads";
  if (name === "surrogate.map_self_heating_3d" || name === "surrogate.predict_self_heating_3d") return "/p/surrogate#part-heating";
  if (name === "surrogate.recheck_bands_3d") return "/p/surrogate#part-loads";
  if (name === "governance.record_hitl_signoff") return "/p/certify#signoff";
  if (name === "certify.check_part_3d") return "/p/certify";
  if (name === "certify.check_revision_3d") return "/p/certify#revision";
  if (name === "certify.evaluate_contract_3d") return "/p/certify#contract";
  return `/c/${encodeURIComponent(name)}`;
}

/** `2026-12-16T07:54:52Z` → `2026-12-16 07:54` in the viewer's time zone. */
export function formatTime(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** Wall time between two timestamps, for a finished job. */
export function formatDuration(start: string | null | undefined, end: string | null | undefined): string {
  if (!start || !end) return "–";
  const s = (new Date(end).getTime() - new Date(start).getTime()) / 1000;
  if (!Number.isFinite(s) || s < 0) return "–";
  if (s < 60) return `${s.toFixed(1)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
