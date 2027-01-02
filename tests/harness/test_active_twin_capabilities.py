"""End-to-end harness tests for FormaMech v0.8 active digital twin capabilities."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from piginot.benchmarks.active_twin_benchmark import (
    ACTIVE_TWIN_BENCHMARK_FILENAME,
    ACTIVE_TWIN_BENCHMARK_SCOPE,
    verify_active_twin_benchmark_report,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.catalog import DOMAIN_REGISTRARS
from piginot.identify.band_diagnostics import (
    BAND_AUDIT_SCOPE,
    BAND_IDENTIFIABILITY_FILENAME,
    DEFAULT_MAX_INFORMATIVE_BAND_DEG,
    DEFAULT_MAX_INFORMATIVE_BAND_MM,
    DEFAULT_MAX_OUTSIDE_SHARE,
    DEFAULT_MIN_SIGN_SHARE,
    verify_band_identifiability_report,
)
from piginot.identify.experiment_planner import (
    ACTIVE_TWIN_REQUEST_FILENAME,
    ACTIVE_TWIN_SCOPE,
    verify_active_twin_report,
)
from tests import read_guard

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_ARM_REPORT = (
    REPO_ROOT / "docs" / "assets" / "validation" / "e2e_robot_arm_check.json"
)


def _setup_box_with_brief(
    harness: FormaMechAgentHarness,
    *,
    pin: bool = False,
) -> dict[str, str]:
    gen = harness.invoke(
        "cad.generate_sample_3d",
        {
            "workspace_dir": "study_3d",
            "template": "box",
            "lx": 60.0,
            "ly": 10.0,
            "lz": 10.0,
            "mesh_size_mm": 10.0,
            "element_type": "tet4",
        },
    )
    assert gen.ok, gen.error_message
    faces = harness.invoke("cad.list_faces_3d", {"workspace_dir": "study_3d"})
    assert faces.ok and faces.result is not None, faces.error_message
    face_map: dict[str, str] = {}
    for fg in faces.result["faces"]:
        tag = str(fg["face_tag"])
        normal = [float(v) for v in fg["normal_mm"]]
        if normal[0] < -0.9:
            face_map["x_min"] = tag
        elif normal[0] > 0.9:
            face_map["x_max"] = tag
        elif normal[2] > 0.9:
            face_map["z_max"] = tag
    assert {"x_min", "x_max", "z_max"} <= set(face_map)
    loaded_face: dict[str, object] = {
        "face_tag": face_map["z_max"],
        "role": "loaded",
        "force_n": [0.0, 0.0, -50.0],
    }
    if pin:
        loaded_face["pin"] = True
    brief = harness.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "study_3d",
            "material": {"preset": "steel-s355"},
            "safety_factor_target": 1.5,
            "faces": [
                {"face_tag": face_map["x_min"], "role": "clamped"},
                loaded_face,
            ],
        },
    )
    assert brief.ok, brief.error_message
    return face_map


def test_discovery_describe_and_check_plan_for_active_twin_capabilities(
    tmp_path: Path,
) -> None:
    assert len(DOMAIN_REGISTRARS) == 10
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=20))

    ingest_caps = harness.invoke("discover.capabilities", {"domain": "ingest_validate"})
    assert ingest_caps.ok and ingest_caps.result is not None
    ingest_names = {c["name"] for c in ingest_caps.result["capabilities"]}
    assert "identify.recommend_next_measurement_3d" in ingest_names
    assert "identify.audit_band_identifiability" in ingest_names

    gov_caps = harness.invoke("discover.capabilities", {"domain": "governance"})
    assert gov_caps.ok and gov_caps.result is not None
    gov_names = {c["name"] for c in gov_caps.result["capabilities"]}
    assert "governance.run_active_twin_benchmark" in gov_names

    desc_plan = harness.invoke(
        "discover.describe", {"name": "identify.recommend_next_measurement_3d"}
    )
    assert desc_plan.ok and desc_plan.result is not None
    assert desc_plan.result["domain"] == "ingest_validate"
    assert desc_plan.result["cost_class"] == "SOLVER_ORACLE"
    assert "linear-elastic" in desc_plan.result["epistemic_scope"].lower()
    assert desc_plan.result["artifacts"] is not None
    assert any(
        o["kind"] == "active_twin_request"
        for o in desc_plan.result["artifacts"]["produces"]
    )
    assert "gage_length_mm" in desc_plan.result["units"]

    desc_band = harness.invoke(
        "discover.describe", {"name": "identify.audit_band_identifiability"}
    )
    assert desc_band.ok and desc_band.result is not None
    assert desc_band.result["domain"] == "ingest_validate"
    assert desc_band.result["cost_class"] == "ZERO_SOLVE"
    assert "diagnostic" in desc_band.result["epistemic_scope"].lower()
    assert any(
        o["kind"] == "band_identifiability_audit"
        for o in desc_band.result["artifacts"]["produces"]
    )

    desc_bench = harness.invoke(
        "discover.describe", {"name": "governance.run_active_twin_benchmark"}
    )
    assert desc_bench.ok and desc_bench.result is not None
    assert desc_bench.result["domain"] == "governance"
    assert desc_bench.result["cost_class"] == "SOLVER_ORACLE"
    assert "unvalidated" in desc_bench.result["epistemic_scope"].lower()
    assert any(
        o["kind"] == "active_twin_benchmark"
        for o in desc_bench.result["artifacts"]["produces"]
    )

    dry_plan = harness.invoke(
        "identify.recommend_next_measurement_3d",
        {
            "readings_path": "study_3d/identification/simulated_readings.csv",
            "alternative_supports": [["face-0001", "face-0002:z"]],
        },
        dry_run=True,
    )
    assert dry_plan.ok and dry_plan.result is not None
    assert dry_plan.result["estimated_fem_solves"] == 2
    assert dry_plan.result["estimate_basis"] == "arguments"

    dry_bench = harness.invoke(
        "governance.run_active_twin_benchmark",
        {"moments": 9, "seed": 0},
        dry_run=True,
    )
    assert dry_bench.ok and dry_bench.result is not None
    assert dry_bench.result["estimated_fem_solves"] == 2

    plan = harness.invoke(
        "discover.check_plan",
        {
            "steps": [
                {"capability": "cad.generate_sample_3d", "arguments": {}},
                {
                    "capability": "cad.set_design_brief_3d",
                    "arguments": {
                        "material": {"preset": "steel-s355"},
                        "faces": [{"face_tag": "face-0001", "role": "clamped"}],
                    },
                },
                {"capability": "identify.simulate_sensor_readings_3d", "arguments": {}},
                {
                    "capability": "identify.reconstruct_from_sensors_3d",
                    "arguments": {
                        "readings_path": "study_3d/identification/simulated_readings.csv"
                    },
                },
                {
                    "capability": "identify.recommend_next_measurement_3d",
                    "arguments": {
                        "readings_path": "study_3d/identification/simulated_readings.csv"
                    },
                },
                {
                    "capability": "identify.audit_band_identifiability",
                    "arguments": {"motions": {"reach": {"no_band": "missing"}}},
                },
                {
                    "capability": "governance.run_active_twin_benchmark",
                    "arguments": {"moments": 9, "seed": 0},
                },
            ]
        },
    )
    assert plan.ok and plan.result is not None, plan.error_message
    step_statuses = [step["status"] for step in plan.result["steps"]]
    assert step_statuses == ["ready"] * 7
    assert plan.result["steps"][4]["produces"][0]["kind"] == "active_twin_request"
    assert (
        plan.result["steps"][5]["produces"][0]["kind"] == "band_identifiability_audit"
    )
    assert plan.result["steps"][6]["produces"][0]["kind"] == "active_twin_benchmark"
    assert plan.result["steps"][6]["estimated_fem_solves"] == 2

    reconstruct_spec, _ = harness.registry.get("identify.reconstruct_from_sensors_3d")
    replay_spec, _ = harness.registry.get("identify.replay_sensor_log_3d")
    band_spec, _ = harness.registry.get("identify.audit_band_identifiability")
    assert "identify.recommend_next_measurement_3d" in harness._curated_next(
        reconstruct_spec
    )
    assert "identify.recommend_next_measurement_3d" in harness._curated_next(
        replay_spec
    )
    assert "robotics.identify_joint_drives" in harness._curated_next(band_spec)


def test_end_to_end_recommend_next_measurement_and_ledger_verification(
    tmp_path: Path,
) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=32))
    face_map = _setup_box_with_brief(harness, pin=False)

    sim = harness.invoke(
        "identify.simulate_sensor_readings_3d",
        {
            "workspace_dir": "study_3d",
            "count": 4,
            "kind": "strain",
            "gage_length_mm": 4.0,
            "noise_sigma_microstrain": 2.0,
            "seed": 0,
        },
    )
    assert sim.ok and sim.result is not None, sim.error_message
    readings_rel = str(sim.result["readings_path"])

    # (a) Auto-generated surface candidates + alternative supports.
    read_guard.take_unrecorded()
    env_auto = harness.invoke(
        "identify.recommend_next_measurement_3d",
        {
            "workspace_dir": "study_3d",
            "readings_path": readings_rel,
            "alternative_supports": [[face_map["x_min"], f"{face_map['x_max']}:z"]],
            "candidate_load_faces": [face_map["z_max"]],
            "max_loaded_faces": 1,
            "auto_surface_candidates": True,
            "max_surface_candidates": 4,
            "gage_length_mm": 4.0,
            "mc_outer_samples": 24,
            "stress_draws_per_hypothesis": 64,
            "seed": 0,
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_auto.ok and env_auto.result is not None, env_auto.error_message
    assert env_auto.budget["fem_solves_used"] == 3  # 1 sim + 2 support factorizations
    assert "identify.reconstruct_from_sensors_3d" in env_auto.allowed_next_actions
    assert env_auto.result["claim"]["numerical_only"] is True
    assert env_auto.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    out_auto = tmp_path / "study_3d" / ACTIVE_TWIN_REQUEST_FILENAME
    assert out_auto.is_file()
    saved_auto = json.loads(out_auto.read_text(encoding="utf-8"))
    ok_auto, errs_auto = verify_active_twin_report(saved_auto)
    assert ok_auto, errs_auto
    assert saved_auto["receipt_sha256"] == env_auto.receipt_sha256
    assert any(a["kind"] == "support_inspection" for a in saved_auto["ranked_actions"])
    assert any(a["kind"] == "sensor_placement" for a in saved_auto["ranked_actions"])

    # (b) Value-free candidate_sensors_path CSV + support inspection, auto off.
    cand_csv = tmp_path / "candidate_sensors.csv"
    cand_csv.write_text(
        "\n".join(
            [
                "sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,gage_length_mm,sigma",
                "Gage #1,strain,30.0,5.0,0.0,1.0,0.0,0.0,4.0,2e-6",
                "Gage #2,strain,45.0,5.0,0.0,1.0,0.0,0.0,4.0,2e-6",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    read_guard.take_unrecorded()
    env_csv = harness.invoke(
        "identify.recommend_next_measurement_3d",
        {
            "workspace_dir": "study_3d",
            "readings_path": readings_rel,
            "candidate_sensors_path": "candidate_sensors.csv",
            "alternative_supports": [[face_map["x_min"], f"{face_map['x_max']}:z"]],
            "candidate_load_faces": [face_map["z_max"]],
            "max_loaded_faces": 1,
            "auto_surface_candidates": False,
            "mc_outer_samples": 24,
            "stress_draws_per_hypothesis": 64,
            "seed": 1,
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_csv.ok and env_csv.result is not None, env_csv.error_message
    saved_csv = json.loads(out_auto.read_text(encoding="utf-8"))
    ok_csv, errs_csv = verify_active_twin_report(saved_csv)
    assert ok_csv, errs_csv
    action_ids = {a["action_id"] for a in saved_csv["ranked_actions"]}
    assert {"gage_1", "gage_2", "support_inspection"} <= action_ids
    used_paths = {str(r["path"]) for r in harness.read_ledger()[-1]["used_files"]}
    assert "candidate_sensors.csv" in used_paths
    assert readings_rel in used_paths

    # (c) pin=True loaded face in design brief is refused fail-closed.
    _setup_box_with_brief(harness, pin=True)
    read_guard.take_unrecorded()
    env_pin = harness.invoke(
        "identify.recommend_next_measurement_3d",
        {
            "workspace_dir": "study_3d",
            "readings_path": readings_rel,
            "candidate_load_faces": [face_map["z_max"]],
            "max_loaded_faces": 1,
            "auto_surface_candidates": False,
            "mc_outer_samples": 24,
            "stress_draws_per_hypothesis": 64,
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_pin.ok is False
    assert "pin" in (env_pin.error_message or "").lower()

    ledger = harness.invoke("governance.verify_session_ledger", {})
    assert ledger.ok and ledger.result is not None
    assert ledger.result["verified"] is True


def test_audit_band_identifiability_capability_on_report_and_csv(
    tmp_path: Path,
) -> None:
    assert E2E_ARM_REPORT.is_file(), f"missing fixture {E2E_ARM_REPORT}"
    shutil.copy2(E2E_ARM_REPORT, tmp_path / "e2e_robot_arm_check.json")
    csv_path = tmp_path / "pos_only.csv"
    csv_path.write_text(
        "\n".join(
            [
                "t_s,q_shoulder_pan_rad,q_elbow_flex_rad",
                "0.00,0.0,0.1",
                "0.01,0.1,0.2",
                "0.02,0.2,0.3",
                "0.03,0.1,0.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    harness = FormaMechAgentHarness(tmp_path)
    read_guard.take_unrecorded()
    env = harness.invoke(
        "identify.audit_band_identifiability",
        {
            "workspace_dir": "study_3d",
            "report_path": "e2e_robot_arm_check.json",
            "joint_log_path": "pos_only.csv",
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env.ok and env.result is not None, env.error_message
    assert env.result["overall_status"] == "CAUSE_UNIDENTIFIABLE"
    assert env.result["torque_audit"]["status"] == "missing"
    assert "large_amplitude" in env.result["missing_band_motions"]
    assert env.result["uninformatively_wide_joints"]
    assert env.result["claim"]["numerical_only"] is True
    assert env.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert "robotics.identify_joint_drives" in env.allowed_next_actions
    assert "robotics.design_joint_excitation" in env.allowed_next_actions

    out_path = tmp_path / "study_3d" / BAND_IDENTIFIABILITY_FILENAME
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    ok_rep, errs_rep = verify_band_identifiability_report(saved)
    assert ok_rep, errs_rep
    assert saved["receipt_sha256"] == env.receipt_sha256
    used_paths = {str(r["path"]) for r in harness.read_ledger()[-1]["used_files"]}
    assert {"e2e_robot_arm_check.json", "pos_only.csv"} <= used_paths

    ledger = harness.invoke("governance.verify_session_ledger", {})
    assert ledger.ok and ledger.result is not None
    assert ledger.result["verified"] is True


def test_run_active_twin_benchmark_capability(tmp_path: Path) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=8))
    read_guard.take_unrecorded()
    # Default-argument invocation must mirror run_builtin_active_twin_benchmark
    # defaults and acquire at least one measurement under decision_voi.
    env = harness.invoke(
        "governance.run_active_twin_benchmark",
        {
            "output_dir": "bench_out",
            "moments": 12,
            "seed": 0,
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env.ok and env.result is not None, env.error_message
    assert env.budget["fem_solves_used"] == 2
    assert "identify.recommend_next_measurement_3d" in env.allowed_next_actions
    assert env.result["claim"]["numerical_only"] is True
    assert env.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert (
        env.result["action_costs"]["fourth_channel"]
        == env.result["action_costs"]["support_inspection"]
    )
    by_policy = {p["policy_name"]: p for p in env.result["policies"]}
    assert set(by_policy) == {
        "decision_voi",
        "information_gain_matched",
        "always_fourth_channel",
        "never_ask",
    }
    assert by_policy["decision_voi"]["total_measurement_cost"] > 0.0

    out_path = tmp_path / "bench_out" / Path(ACTIVE_TWIN_BENCHMARK_FILENAME).name
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    ok_rep, errs_rep = verify_active_twin_benchmark_report(saved)
    assert ok_rep, errs_rep
    assert saved["receipt_sha256"] == env.receipt_sha256

    # Empty/whitespace output_dir matches artifacts.py _benchmark_output -> benchmarks/
    plan = harness.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "governance.run_active_twin_benchmark",
                    "arguments": {"output_dir": "", "moments": 6, "seed": 0},
                }
            ]
        },
    )
    assert plan.ok and plan.result is not None, plan.error_message
    assert (
        plan.result["steps"][0]["produces"][0]["path"] == ACTIVE_TWIN_BENCHMARK_FILENAME
    )
    plan_ws = harness.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "governance.run_active_twin_benchmark",
                    "arguments": {"output_dir": "   ", "moments": 6, "seed": 0},
                }
            ]
        },
    )
    assert plan_ws.ok and plan_ws.result is not None, plan_ws.error_message
    assert (
        plan_ws.result["steps"][0]["produces"][0]["path"]
        == ACTIVE_TWIN_BENCHMARK_FILENAME
    )
    env_empty = harness.invoke(
        "governance.run_active_twin_benchmark",
        {
            "output_dir": "",
            "moments": 6,
            "mc_outer_samples": 16,
            "stress_draws_per_hypothesis": 32,
            "seed": 0,
        },
    )
    assert env_empty.ok and env_empty.result is not None, env_empty.error_message
    assert env_empty.result["report_path"] == ACTIVE_TWIN_BENCHMARK_FILENAME
    assert (tmp_path / ACTIVE_TWIN_BENCHMARK_FILENAME).is_file()
    assert not (tmp_path / Path(ACTIVE_TWIN_BENCHMARK_FILENAME).name).exists()

    ledger = harness.invoke("governance.verify_session_ledger", {})
    assert ledger.ok and ledger.result is not None
    assert ledger.result["verified"] is True


def test_build_default_registry_keeps_active_twin_engines_lazy() -> None:
    # Note: torch and piginot.fem are pre-loaded outside active_twin.py by
    # piginot/verification/confidence.py:29 (via harness.catalog) and
    # piginot/ui/workbench_3d/state_3d.py:25 (via harness.domains.load_envelope).
    # Assert here that (a) build_default_registry() never imports any v0.8
    # active-twin engine module and (b) active_twin.register_capabilities()
    # adds zero modules to sys.modules (no torch/scipy/fem/engine imports).
    program = """
import sys
from piginot.harness.catalog import build_default_registry
from piginot.harness.domains import active_twin, cad
from piginot.harness.registry import CapabilityRegistry

reg = build_default_registry()
for name in (
    'identify.recommend_next_measurement_3d',
    'identify.audit_band_identifiability',
    'governance.run_active_twin_benchmark',
):
    assert reg.has(name), f'missing {name}'

forbidden_engines = (
    'piginot.identify.experiment_planner',
    'piginot.identify.band_diagnostics',
    'piginot.benchmarks.active_twin_benchmark',
)
loaded_engines = sorted(
    mod
    for mod in sys.modules
    if any(
        mod == prefix or mod.startswith(prefix + '.')
        for prefix in forbidden_engines
    )
)
assert not loaded_engines, f'eagerly loaded v0.8 engine modules: {loaded_engines}'

sub = CapabilityRegistry()
cad._register_cad_capabilities(sub)
before = set(sys.modules)
active_twin.register_capabilities(sub)
added = sorted(set(sys.modules) - before)
assert not added, f'active_twin.register_capabilities() imported modules: {added}'
"""
    proc = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    from piginot.harness.catalog import build_default_registry

    default_reg = build_default_registry()
    assert (
        default_reg.get("identify.recommend_next_measurement_3d")[0].epistemic_scope
        == ACTIVE_TWIN_SCOPE
    )
    band_spec = default_reg.get("identify.audit_band_identifiability")[0]
    assert band_spec.epistemic_scope == BAND_AUDIT_SCOPE
    band_props = band_spec.input_schema["properties"]
    assert (
        band_props["max_informative_band_deg"]["default"]
        == DEFAULT_MAX_INFORMATIVE_BAND_DEG
    )
    assert (
        band_props["max_informative_band_mm"]["default"]
        == DEFAULT_MAX_INFORMATIVE_BAND_MM
    )
    assert band_props["max_outside_share"]["default"] == DEFAULT_MAX_OUTSIDE_SHARE
    assert band_props["min_sign_share"]["default"] == DEFAULT_MIN_SIGN_SHARE
    bench_spec = default_reg.get("governance.run_active_twin_benchmark")[0]
    assert bench_spec.epistemic_scope == ACTIVE_TWIN_BENCHMARK_SCOPE
    from piginot.benchmarks.active_twin_benchmark import (
        run_builtin_active_twin_benchmark,
    )

    builtin_policy = run_builtin_active_twin_benchmark(moments=6, seed=0).policy
    bench_props = bench_spec.input_schema["properties"]
    for key in (
        "false_pass_cost",
        "false_fail_cost",
        "unresolved_cost",
        "mc_outer_samples",
        "stress_draws_per_hypothesis",
    ):
        assert bench_props[key]["default"] == builtin_policy[key], (
            f"governance.run_active_twin_benchmark default {key}="
            f"{bench_props[key]['default']!r} != builtin {builtin_policy[key]!r}"
        )
