---
name: formamech-agent
description: Operate FormaMech's full verified solid mechanics, 3D FEM, multiphysics, neural operator, generative design, and ASME V&V 10 platform via the Universal Agent Harness (MCP, CLI, or Python SDK).
---

# FormaMech Agent Harness Skill

Use this skill whenever an engineering task requires 2D/3D CAD import, finite-strain FEM, multiphysics (shells, buckling, dynamics, plasticity, thermo-mechanics, modal, contact), neural surrogate training/serving, generative topology/shape optimization, CAE archive ingestion, or experimental ASME V&V 10 validation.

## Standard Autonomous Workflow

1. **Discover capabilities progressively:**
   - MCP: call `discover_capabilities` (optionally with `domain` in `discover|cad|fem|multiphysics|surrogate|optimize|robotics|ingest_validate|export|governance`).
   - CLI: `formamech agent capabilities --domain <domain>`.
2. **Inspect exact schema before invoking:**
   - MCP: `describe_capability({"name": "<capability>"})`.
   - CLI: `formamech agent describe <capability>`.
3. **Dry-run costly solves/training when uncertain:**
   - Pass `"dry_run": true` to verify argument types and remaining FEM/epoch budget before execution.
4. **Execute & Chain Verified Steps:**
   - Every invocation appends a SHA-256 hash-chained entry to `.formamech-agent/ledger.jsonl` and returns a structured `HarnessEnvelope` with `receipt_sha256`, `artifact_paths`, `budget`, and `allowed_next_actions`.
5. **Verify Before Reporting:**
   - Call `governance.verify_session_ledger` (and `governance.verify_receipt` when serving bundles) before presenting final engineering numbers or exported `.vtu`/`.glb`/`.fmu` artifacts.
   - Always state epistemic scope explicitly: numerical FEM verification (`ClaimLevel`) vs. physical coupon validation (`ExperimentalValidationTier`).

## Working on a Robot

1. Start with `robotics.robot_status`. It lists each step from the robot file to hardware as `done`, `check` (run, and the answer was no), `out_of_date` (the robot changed since) or `to_do`, and `next_steps` says what to run next and why. In an empty project it asks for `robotics.import_robot`.
2. Mounting a part (`robotics.mount_part_on_robot`) or fitting the drives (`robotics.identify_joint_drives`) changes the robot, so runs made before it are out of date. Do these first, then the pose, motion, standing or walking, motor heat and exports.
3. To put the safety filter on the robot, run `control.robot_mpc_track` with `filter_type: "fast"` and the floor, sphere and payload range of the real cell, then `export.ros2_robot_safety_package`: the node runs the filter that run tested. Change limits, margin or rate in the run, not in the export.
4. To run a humanoid's stand or walk on its own computer, run `control.humanoid_stand` or `control.humanoid_walk` until the robot gets there, then `export.humanoid_controller_c99` with `mujoco_check: true`: it writes the controller of that run as C code. Read `checks.compiled` and `checks.mujoco` in the result before you call it checked, and tell the user what `not_tested` lists: the robot needs its own state estimate.
5. For soft fingers, mesh the fingertip and set its design brief, run `robotics.fingertip_pad` once for the object's radius, friction and largest squeeze, then `robotics.robot_grasp_check` with `own_fingertip: true` for each pose or object. Take the squeeze from `tactile.pads_hold_from`: `holds` and `min_grasp_force_n` come from friction at a point and are too small for a soft pad.
6. After a test, run `robotics.contact_log_check` on the force log. `slip_unclear` means that friction on one surface cannot explain the log: ask for the friction and the contact axis, or treat it as several contacts. Set `jam_behind_mm` to the tolerance of the task, and `own_fingertip: true` for a finger with a measured fingertip.
7. Check a longer sequence with `discover.check_plan` before running it.

## Resource & Epistemic Safety Guards (CloakFEM Circuit-Breaker)

- **Pre-Assembly Mesh Pathology Refusal:** All 3D/2D FEM invocations inspect tetrahedral/triangular signed measure, aspect ratio (`max_mesh_aspect_ratio`), and minimum dihedral angle (`min_dihedral_angle_deg`) before allocating stiffness matrices. On `PATHOLOGICAL_MESH_REFUSED`, coarsen or remesh the geometry rather than retrying the same degenerate mesh.
- **Per-Call Wall-Time, RSS & Conditioning Ceilings:** Every capability runs under bounded per-call wall-time (`max_call_wall_time_s`), RSS (`max_call_rss_mb`), and sparse conditioning checks (`max_estimated_condition_number`). On `CALL_RESOURCE_LIMIT`, reduce DOFs or split the sweep.
- **Epistemic Firewall:** Tool calls can **never** pass `claim_level`, `experimental_validation_tier`, or `bypass_*` keys (`EPISTEMIC_ELEVATION_FORBIDDEN`). Verification tiers are strictly solver-computed read-only outputs; physical validation requires running `validate.experimental_vv10` against blind physical coupon holdouts.
