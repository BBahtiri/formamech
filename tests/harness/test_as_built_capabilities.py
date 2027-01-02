"""End-to-end harness tests for FormaMech v0.9 as-built specimen twin capabilities."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from piginot.as_built.ledger import (
    SPECIMEN_TWIN_FILENAME,
    SPECIMEN_TWIN_SCOPE,
    verify_specimen_twin_record,
)
from piginot.as_built.mechanics import (
    AS_BUILT_REPORT_FILENAME,
    AS_BUILT_SCOPE,
    verify_as_built_report,
)
from piginot.benchmarks.as_built_benchmark import (
    AS_BUILT_BENCHMARK_FILENAME,
    AS_BUILT_BENCHMARK_SCOPE,
    run_builtin_as_built_benchmark,
    verify_as_built_benchmark_report,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.catalog import DOMAIN_REGISTRARS
from piginot.workbench_api.pages import page_for
from tests import read_guard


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
            "lx": 40.0,
            "ly": 12.0,
            "lz": 12.0,
            "mesh_size_mm": 8.0,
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
    loaded_tag = face_map["z_max"] if pin else face_map["x_max"]
    loaded_face: dict[str, object] = {
        "face_tag": loaded_tag,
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


def _make_box_ct_volume(
    *,
    lx: float = 40.0,
    ly: float = 12.0,
    lz: float = 12.0,
    pore_center_mm: tuple[float, float, float] | None = (8.0, 6.0, 9.0),
    pore_radius_mm: float = 1.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = np.array([-2.0, -2.0, -2.0], dtype=np.float64)
    voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    shape = (44, 16, 16)
    xs = origin[0] + (np.arange(shape[0], dtype=np.float64) + 0.5) * voxel_size[0]
    ys = origin[1] + (np.arange(shape[1], dtype=np.float64) + 0.5) * voxel_size[1]
    zs = origin[2] + (np.arange(shape[2], dtype=np.float64) + 0.5) * voxel_size[2]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    d_box = np.maximum.reduce([-gx, gx - lx, -gy, gy - ly, -gz, gz - lz])
    if pore_center_mm is not None:
        cx, cy, cz = pore_center_mm
        d_pore = pore_radius_mm - np.sqrt(
            (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2
        )
        sdf = np.maximum(d_box, d_pore)
    else:
        sdf = d_box
    volume = np.clip(0.5 - sdf * 0.7, 0.15, 0.85)
    return volume, voxel_size, origin


def test_discovery_describe_check_plan_and_workbench_pages_for_as_built(
    tmp_path: Path,
) -> None:
    assert len(DOMAIN_REGISTRARS) == 10
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=20))

    ingest_caps = harness.invoke("discover.capabilities", {"domain": "ingest_validate"})
    assert ingest_caps.ok and ingest_caps.result is not None
    ingest_names = {c["name"] for c in ingest_caps.result["capabilities"]}
    assert "validate.inspect_as_built_specimen_3d" in ingest_names
    assert "validate.get_specimen_twin_record" in ingest_names

    gov_caps = harness.invoke("discover.capabilities", {"domain": "governance"})
    assert gov_caps.ok and gov_caps.result is not None
    gov_names = {c["name"] for c in gov_caps.result["capabilities"]}
    assert "governance.run_as_built_benchmark" in gov_names

    assert page_for("validate.inspect_as_built_specimen_3d") == "validate"
    assert page_for("validate.get_specimen_twin_record") == "validate"
    assert page_for("governance.run_as_built_benchmark") == "certify"

    desc_insp = harness.invoke(
        "discover.describe", {"name": "validate.inspect_as_built_specimen_3d"}
    )
    assert desc_insp.ok and desc_insp.result is not None
    assert desc_insp.result["domain"] == "ingest_validate"
    assert desc_insp.result["cost_class"] == "SOLVER_ORACLE"
    assert "murakami" in desc_insp.result["epistemic_scope"].lower()
    assert "fixture_stiffness_n_per_mm" in desc_insp.result["units"]
    assert "max_surface_deviation_mm" in desc_insp.result["units"]
    assert {o["kind"] for o in desc_insp.result["artifacts"]["produces"]} == {
        "as_built_report",
        "specimen_twin_record",
    }

    desc_ledger = harness.invoke(
        "discover.describe", {"name": "validate.get_specimen_twin_record"}
    )
    assert desc_ledger.ok and desc_ledger.result is not None
    assert desc_ledger.result["domain"] == "ingest_validate"
    assert desc_ledger.result["cost_class"] == "ZERO_SOLVE"
    assert "unvalidated" in desc_ledger.result["epistemic_scope"].lower()

    desc_bench = harness.invoke(
        "discover.describe", {"name": "governance.run_as_built_benchmark"}
    )
    assert desc_bench.ok and desc_bench.result is not None
    assert desc_bench.result["domain"] == "governance"
    assert desc_bench.result["cost_class"] == "SOLVER_ORACLE"
    assert "unvalidated" in desc_bench.result["epistemic_scope"].lower()
    assert "fixture_stiffness_n_per_mm" in desc_bench.result["units"]
    assert any(
        o["kind"] == "as_built_benchmark"
        for o in desc_bench.result["artifacts"]["produces"]
    )

    dry_insp = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {"serial_number": "SN-001", "scan_path": "scans/sn001.npz"},
        dry_run=True,
    )
    assert dry_insp.ok and dry_insp.result is not None
    assert dry_insp.result["estimated_fem_solves"] == 1

    dry_bench = harness.invoke(
        "governance.run_as_built_benchmark",
        {"n_specimens": 6, "seed": 0},
        dry_run=True,
    )
    assert dry_bench.ok and dry_bench.result is not None
    assert dry_bench.result["estimated_fem_solves"] == 2

    scan_file = tmp_path / "scans" / "sn001.npz"
    scan_file.parent.mkdir(parents=True, exist_ok=True)
    vol, vox, org = _make_box_ct_volume()
    np.savez(scan_file, volume=vol, voxel_size_mm=vox, origin_mm=org)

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
                {
                    "capability": "validate.inspect_as_built_specimen_3d",
                    "arguments": {
                        "serial_number": "SN-001",
                        "scan_path": "scans/sn001.npz",
                    },
                },
                {
                    "capability": "validate.get_specimen_twin_record",
                    "arguments": {"serial_number": "SN-001"},
                },
                {
                    "capability": "governance.run_as_built_benchmark",
                    "arguments": {"n_specimens": 6, "seed": 0},
                },
            ]
        },
    )
    assert plan.ok and plan.result is not None, plan.error_message
    assert [step["status"] for step in plan.result["steps"]] == ["ready"] * 5
    insp_produces = {p["kind"]: p["path"] for p in plan.result["steps"][2]["produces"]}
    assert insp_produces == {
        "as_built_report": f"study_3d/specimens/SN-001/{AS_BUILT_REPORT_FILENAME}",
        "specimen_twin_record": f"study_3d/specimens/SN-001/{SPECIMEN_TWIN_FILENAME}",
    }
    assert plan.result["steps"][3]["needs"][0]["status"] == "planned"
    assert plan.result["steps"][4]["produces"][0]["kind"] == "as_built_benchmark"
    assert plan.result["steps"][4]["estimated_fem_solves"] == 2

    # Traversal serial_number must be rejected before path construction.
    bad_serial = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {"serial_number": "../escape", "scan_path": "scans/sn001.npz"},
    )
    assert bad_serial.ok is False
    assert "serial_number" in (bad_serial.error_message or "").lower()

    bad_serial_get = harness.invoke(
        "validate.get_specimen_twin_record",
        {"serial_number": "a/b"},
    )
    assert bad_serial_get.ok is False

    # Curated next-action chaining.
    check_spec, _ = harness.registry.get("certify.check_part_3d")
    hunt_spec, _ = harness.registry.get("certify.hunt_worst_load_3d")
    insp_spec, _ = harness.registry.get("validate.inspect_as_built_specimen_3d")
    ledger_spec, _ = harness.registry.get("validate.get_specimen_twin_record")
    bench_spec, _ = harness.registry.get("governance.run_as_built_benchmark")
    assert "validate.inspect_as_built_specimen_3d" in harness._curated_next(check_spec)
    assert "validate.inspect_as_built_specimen_3d" in harness._curated_next(hunt_spec)
    assert "validate.get_specimen_twin_record" in harness._curated_next(insp_spec)
    assert "governance.run_as_built_benchmark" in harness._curated_next(ledger_spec)
    assert "validate.inspect_as_built_specimen_3d" in harness._curated_next(bench_spec)


def test_end_to_end_as_built_inspection_ledger_physical_test_and_read_guard(
    tmp_path: Path,
) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=24))
    _setup_box_with_brief(harness, pin=False)

    check = harness.invoke(
        "certify.check_part_3d",
        {"workspace_dir": "study_3d", "peak_check": "never", "held_out": False},
    )
    assert check.ok, check.error_message
    solves_after_check = check.budget["fem_solves_used"]

    # (a) Volumetric CT (.npz) inspection + saved part_check.json receipt.
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir(parents=True, exist_ok=True)
    vol, vox, org = _make_box_ct_volume()
    npz_path = scans_dir / "sn001.npz"
    np.savez(npz_path, volume=vol, voxel_size_mm=vox, origin_mm=org)

    read_guard.take_unrecorded()
    env_npz = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-001",
            "scan_path": "scans/sn001.npz",
            "fixture_stiffness_n_per_mm": 5000.0,
            "manufacturing_metadata": {"build_id": "B-42"},
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_npz.ok and env_npz.result is not None, env_npz.error_message
    assert env_npz.budget["fem_solves_used"] == solves_after_check + 1
    assert "validate.get_specimen_twin_record" in env_npz.allowed_next_actions
    assert env_npz.result["claim"]["numerical_only"] is True
    assert env_npz.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert env_npz.result["claim"]["absolute_fatigue_life_claimed"] is False
    assert env_npz.result["fixture_spec"]["fixture_stiffness_n_per_mm"] == 5000.0
    assert env_npz.result["pore_analysis"]["internal_inspection_available"] is True

    report_path = (
        tmp_path / "study_3d" / "specimens" / "SN-001" / AS_BUILT_REPORT_FILENAME
    )
    ledger_path = (
        tmp_path / "study_3d" / "specimens" / "SN-001" / SPECIMEN_TWIN_FILENAME
    )
    assert report_path.is_file()
    assert ledger_path.is_file()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    ok_rep, errs_rep = verify_as_built_report(saved_report)
    assert ok_rep, errs_rep
    assert saved_report["receipt_sha256"] == env_npz.receipt_sha256
    assert "fixture_spec" not in saved_report
    used_npz = {str(r["path"]) for r in harness.read_ledger()[-1]["used_files"]}
    assert "scans/sn001.npz" in used_npz
    assert "study_3d/certification_3d/part_check.json" in used_npz

    # (b) Re-inspect with .npy + adjacent JSON sidecar: records sidecar AND existing ledger.
    npy_path = scans_dir / "sn001_v2.npy"
    np.save(npy_path, vol)
    sidecar_path = scans_dir / "sn001_v2.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "voxel_size_mm": [1.0, 1.0, 1.0],
                "origin_mm": [-2.0, -2.0, -2.0],
                "threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )
    read_guard.take_unrecorded()
    env_npy = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-001",
            "scan_path": "scans/sn001_v2.npy",
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_npy.ok and env_npy.result is not None, env_npy.error_message
    used_npy = {str(r["path"]) for r in harness.read_ledger()[-1]["used_files"]}
    assert "scans/sn001_v2.npy" in used_npy
    assert "scans/sn001_v2.json" in used_npy
    assert f"study_3d/specimens/SN-001/{SPECIMEN_TWIN_FILENAME}" in used_npy

    # (c) Read specimen twin ledger (read-only).
    read_guard.take_unrecorded()
    env_get = harness.invoke(
        "validate.get_specimen_twin_record",
        {"workspace_dir": "study_3d", "serial_number": "SN-001"},
    )
    assert read_guard.take_unrecorded() == []
    assert env_get.ok and env_get.result is not None, env_get.error_message
    assert env_get.result["verified"] is True
    assert env_get.result["physical_tests_recorded"] == 0
    assert env_get.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert env_get.result["claim"]["absolute_fatigue_life_claimed"] is False

    # (d) Record physical coupon test event while preserving UNVALIDATED cap.
    read_guard.take_unrecorded()
    env_phys = harness.invoke(
        "validate.get_specimen_twin_record",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-001",
            "record_physical_test": {
                "role": "VALIDATION_HOLDOUT",
                "measured_stiffness_n_per_mm": 1200.0,
                "measurement_std_n_per_mm": 10.0,
                "fixture_stiffness_n_per_mm": 5000.0,
                "notes": "coupon stiffness check",
            },
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_phys.ok and env_phys.result is not None, env_phys.error_message
    assert env_phys.result["physical_tests_recorded"] == 1
    assert env_phys.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    saved_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ok_led, errs_led = verify_specimen_twin_record(saved_ledger)
    assert ok_led, errs_led
    assert saved_ledger["receipt_sha256"] == env_phys.receipt_sha256

    # (e) Malformed part_check.json returns REFUSED cleanly without crashing.
    pc_path = tmp_path / "study_3d" / "certification_3d" / "part_check.json"
    pc_path.write_text("{not valid json", encoding="utf-8")
    read_guard.take_unrecorded()
    env_bad_pc = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-002",
            "scan_path": "scans/sn001.npz",
            "update_ledger": False,
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_bad_pc.ok and env_bad_pc.result is not None, env_bad_pc.error_message
    assert env_bad_pc.result["overall_status"] == "REFUSED"
    assert env_bad_pc.result["ledger_path"] is None

    # (f) pin=True loaded face in design brief is refused fail-closed before solving.
    _setup_box_with_brief(harness, pin=True)
    solves_before_pin = harness.fem_solves_used
    read_guard.take_unrecorded()
    env_pin = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-PIN",
            "scan_path": "scans/sn001.npz",
        },
    )
    assert read_guard.take_unrecorded() == []
    assert env_pin.ok is False
    assert "pin" in (env_pin.error_message or "").lower()
    assert harness.fem_solves_used == solves_before_pin

    ledger = harness.invoke("governance.verify_session_ledger", {})
    assert ledger.ok and ledger.result is not None
    assert ledger.result["verified"] is True


def test_run_as_built_benchmark_capability_and_empty_output_dir(
    tmp_path: Path,
) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=10))
    read_guard.take_unrecorded()
    env = harness.invoke(
        "governance.run_as_built_benchmark",
        {"output_dir": "bench_out", "n_specimens": 6, "seed": 0},
    )
    assert read_guard.take_unrecorded() == []
    assert env.ok and env.result is not None, env.error_message
    assert env.budget["fem_solves_used"] == 2
    assert "validate.inspect_as_built_specimen_3d" in env.allowed_next_actions
    assert env.result["claim"]["numerical_only"] is True
    assert env.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert env.result["claim"]["absolute_fatigue_life_claimed"] is False

    out_path = tmp_path / "bench_out" / Path(AS_BUILT_BENCHMARK_FILENAME).name
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    ok_rep, errs_rep = verify_as_built_benchmark_report(saved)
    assert ok_rep, errs_rep
    assert saved["receipt_sha256"] == env.receipt_sha256

    # Empty and whitespace output_dir map consistently to benchmarks/.
    for empty_val in ("", "   "):
        plan = harness.invoke(
            "discover.check_plan",
            {
                "steps": [
                    {
                        "capability": "governance.run_as_built_benchmark",
                        "arguments": {"output_dir": empty_val, "n_specimens": 6},
                    }
                ]
            },
        )
        assert plan.ok and plan.result is not None, plan.error_message
        assert (
            plan.result["steps"][0]["produces"][0]["path"]
            == AS_BUILT_BENCHMARK_FILENAME
        )

    env_empty = harness.invoke(
        "governance.run_as_built_benchmark",
        {"output_dir": "", "n_specimens": 6, "seed": 0},
    )
    assert env_empty.ok and env_empty.result is not None, env_empty.error_message
    assert env_empty.result["report_path"] == AS_BUILT_BENCHMARK_FILENAME
    assert (tmp_path / AS_BUILT_BENCHMARK_FILENAME).is_file()
    assert not (tmp_path / Path(AS_BUILT_BENCHMARK_FILENAME).name).exists()

    # Rooted absolute path must be refused (never stripped to a relative dir).
    env_abs = harness.invoke(
        "governance.run_as_built_benchmark",
        {"output_dir": "/outside", "n_specimens": 6, "seed": 0},
    )
    assert env_abs.ok is False
    assert env_abs.error_code == "SANDBOX_VIOLATION"

    ledger = harness.invoke("governance.verify_session_ledger", {})
    assert ledger.ok and ledger.result is not None
    assert ledger.result["verified"] is True


def test_build_default_registry_keeps_as_built_engines_lazy() -> None:
    program = """
import sys
from piginot.harness.catalog import build_default_registry
from piginot.harness.domains import as_built, cad
from piginot.harness.registry import CapabilityRegistry

reg = build_default_registry()
for name in (
    'validate.inspect_as_built_specimen_3d',
    'validate.get_specimen_twin_record',
    'governance.run_as_built_benchmark',
):
    assert reg.has(name), f'missing {name}'

forbidden_engines = (
    'piginot.as_built',
    'piginot.benchmarks.as_built_benchmark',
)
loaded_engines = sorted(
    mod
    for mod in sys.modules
    if any(
        mod == prefix or mod.startswith(prefix + '.')
        for prefix in forbidden_engines
    )
)
assert not loaded_engines, f'eagerly loaded v0.9 engine modules: {loaded_engines}'

sub = CapabilityRegistry()
cad._register_cad_capabilities(sub)
before = set(sys.modules)
as_built.register_capabilities(sub)
added = sorted(set(sys.modules) - before)
assert not added, f'as_built.register_capabilities() imported modules: {added}'
"""
    proc = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    from piginot.harness.catalog import build_default_registry

    default_reg = build_default_registry()
    assert (
        default_reg.get("validate.inspect_as_built_specimen_3d")[0].epistemic_scope
        == AS_BUILT_SCOPE
    )
    assert (
        default_reg.get("validate.get_specimen_twin_record")[0].epistemic_scope
        == SPECIMEN_TWIN_SCOPE
    )
    bench_spec = default_reg.get("governance.run_as_built_benchmark")[0]
    assert bench_spec.epistemic_scope == AS_BUILT_BENCHMARK_SCOPE
    sig = inspect.signature(run_builtin_as_built_benchmark)
    bench_props = bench_spec.input_schema["properties"]
    for key in (
        "n_specimens",
        "homogenization_law",
        "fixture_stiffness_n_per_mm",
        "seed",
    ):
        assert bench_props[key]["default"] == sig.parameters[key].default


def test_inspect_specimen_refuses_escaping_specimen_dir_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    harness = FormaMechAgentHarness(
        project_root, budget=HarnessBudget(max_fem_solves=8)
    )
    _setup_box_with_brief(harness, pin=False)

    scan_file = project_root / "scans" / "sn001.npz"
    scan_file.parent.mkdir(parents=True, exist_ok=True)
    vol, vox, org = _make_box_ct_volume()
    np.savez(scan_file, volume=vol, voxel_size_mm=vox, origin_mm=org)

    specimens_path = project_root / "study_3d" / "specimens"
    used_real_link = False
    try:
        os.symlink(outside_dir, specimens_path, target_is_directory=True)
        used_real_link = True
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if "specimens" in self.parts and project_root in self.parents:
                return outside_dir / self.name
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    try:
        solves_before = harness.fem_solves_used
        env = harness.invoke(
            "validate.inspect_as_built_specimen_3d",
            {
                "workspace_dir": "study_3d",
                "serial_number": "SN-ESC",
                "scan_path": "scans/sn001.npz",
            },
        )
        assert env.ok is False
        assert env.error_code == "SANDBOX_VIOLATION"
        assert harness.fem_solves_used == solves_before
        assert list(outside_dir.rglob("*")) == []
    finally:
        if used_real_link and specimens_path.is_symlink():
            specimens_path.unlink()


def test_omitted_workspace_dir_follows_last_3d_workspace(tmp_path: Path) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=12))
    gen = harness.invoke(
        "cad.generate_sample_3d",
        {
            "workspace_dir": "custom_part",
            "template": "box",
            "lx": 40.0,
            "ly": 12.0,
            "lz": 12.0,
            "mesh_size_mm": 8.0,
            "element_type": "tet4",
        },
    )
    assert gen.ok, gen.error_message
    faces = harness.invoke("cad.list_faces_3d", {"workspace_dir": "custom_part"})
    assert faces.ok and faces.result is not None, faces.error_message
    face_map: dict[str, str] = {}
    for fg in faces.result["faces"]:
        tag = str(fg["face_tag"])
        normal = [float(v) for v in fg["normal_mm"]]
        if normal[0] < -0.9:
            face_map["x_min"] = tag
        elif normal[0] > 0.9:
            face_map["x_max"] = tag
    brief = harness.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "custom_part",
            "material": {"preset": "steel-s355"},
            "safety_factor_target": 1.5,
            "faces": [
                {"face_tag": face_map["x_min"], "role": "clamped"},
                {
                    "face_tag": face_map["x_max"],
                    "role": "loaded",
                    "force_n": [0.0, 0.0, -50.0],
                },
            ],
        },
    )
    assert brief.ok, brief.error_message
    assert harness._state_kv["last_3d_workspace"] == "custom_part"

    scan_file = tmp_path / "scans" / "sn_custom.npz"
    scan_file.parent.mkdir(parents=True, exist_ok=True)
    vol, vox, org = _make_box_ct_volume()
    np.savez(scan_file, volume=vol, voxel_size_mm=vox, origin_mm=org)

    plan = harness.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "validate.inspect_as_built_specimen_3d",
                    "arguments": {
                        "serial_number": "SN-CUSTOM",
                        "scan_path": "scans/sn_custom.npz",
                    },
                },
                {
                    "capability": "validate.get_specimen_twin_record",
                    "arguments": {"serial_number": "SN-CUSTOM"},
                },
            ]
        },
    )
    assert plan.ok and plan.result is not None, plan.error_message
    assert [step["status"] for step in plan.result["steps"]] == ["ready", "ready"]
    insp_produces = {p["kind"]: p["path"] for p in plan.result["steps"][0]["produces"]}
    assert insp_produces == {
        "as_built_report": f"custom_part/specimens/SN-CUSTOM/{AS_BUILT_REPORT_FILENAME}",
        "specimen_twin_record": f"custom_part/specimens/SN-CUSTOM/{SPECIMEN_TWIN_FILENAME}",
    }
    assert plan.result["steps"][1]["needs"][0]["status"] == "planned"
    assert (
        plan.result["steps"][1]["needs"][0]["path"]
        == f"custom_part/specimens/SN-CUSTOM/{SPECIMEN_TWIN_FILENAME}"
    )

    # First run with explicit workspace_dir after pointing last_3d_workspace elsewhere
    # to verify _inspect_specimen updates last_3d_workspace to the inspected workspace.
    harness._state_kv["last_3d_workspace"] = "other_part"
    env_explicit = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "custom_part",
            "serial_number": "SN-CUSTOM",
            "scan_path": "scans/sn_custom.npz",
        },
    )
    assert env_explicit.ok and env_explicit.result is not None, (
        env_explicit.error_message
    )
    assert harness._state_kv["last_3d_workspace"] == "custom_part"

    # Now omit workspace_dir on both inspect and get_specimen_twin_record.
    env_insp = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "serial_number": "SN-CUSTOM",
            "scan_path": "scans/sn_custom.npz",
        },
    )
    assert env_insp.ok and env_insp.result is not None, env_insp.error_message
    assert env_insp.result["workspace_dir"] == "custom_part"
    assert (
        env_insp.result["report_path"]
        == f"custom_part/specimens/SN-CUSTOM/{AS_BUILT_REPORT_FILENAME}"
    )
    assert not (tmp_path / "study_3d").exists()

    env_get = harness.invoke(
        "validate.get_specimen_twin_record",
        {"serial_number": "SN-CUSTOM"},
    )
    assert env_get.ok and env_get.result is not None, env_get.error_message
    assert env_get.result["workspace_dir"] == "custom_part"
    assert (
        env_get.result["ledger_path"]
        == f"custom_part/specimens/SN-CUSTOM/{SPECIMEN_TWIN_FILENAME}"
    )


def test_inspect_specimen_preverifies_existing_ledger_before_solve_or_report_overwrite(
    tmp_path: Path,
) -> None:
    from piginot.as_built.ledger import create_or_update_specimen_twin

    harness = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=12))
    _setup_box_with_brief(harness, pin=False)
    scan_file = tmp_path / "scans" / "sn_pre.npz"
    scan_file.parent.mkdir(parents=True, exist_ok=True)
    vol, vox, org = _make_box_ct_volume()
    np.savez(scan_file, volume=vol, voxel_size_mm=vox, origin_mm=org)

    first = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-PRE",
            "scan_path": "scans/sn_pre.npz",
        },
    )
    assert first.ok, first.error_message
    report_path = (
        tmp_path / "study_3d" / "specimens" / "SN-PRE" / AS_BUILT_REPORT_FILENAME
    )
    ledger_path = (
        tmp_path / "study_3d" / "specimens" / "SN-PRE" / SPECIMEN_TWIN_FILENAME
    )
    orig_report_bytes = report_path.read_bytes()

    # 1. Tampered ledger fails cleanly with zero FEM solves consumed & report untouched
    tampered = json.loads(ledger_path.read_text(encoding="utf-8"))
    tampered["latest_overall_status"] = "STILL_APPLICABLE"
    tampered["receipt_sha256"] = "0" * 64
    ledger_path.write_text(json.dumps(tampered), encoding="utf-8")
    solves_before = harness.fem_solves_used
    env_tamper = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-PRE",
            "scan_path": "scans/sn_pre.npz",
        },
    )
    assert env_tamper.ok is False
    assert harness.fem_solves_used == solves_before
    assert report_path.read_bytes() == orig_report_bytes

    # 2. Geometry-conflicting valid ledger fails cleanly with zero FEM solves consumed
    ledger_path.unlink()
    create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-PRE",
        nominal_geometry_id="conflicting-other-geom",
        nominal_brief_sha256="f" * 64,
        timestamp_utc="2026-01-01T00:00:00Z",
    )
    solves_before_geo = harness.fem_solves_used
    env_geo = harness.invoke(
        "validate.inspect_as_built_specimen_3d",
        {
            "workspace_dir": "study_3d",
            "serial_number": "SN-PRE",
            "scan_path": "scans/sn_pre.npz",
        },
    )
    assert env_geo.ok is False
    assert harness.fem_solves_used == solves_before_geo
    assert report_path.read_bytes() == orig_report_bytes


def test_run_benchmark_refuses_escaping_report_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    outside_file = tmp_path / "outside_bench.json"
    outside_file.write_text('{"sentinel": true}\n', encoding="utf-8")
    harness = FormaMechAgentHarness(
        project_root, budget=HarnessBudget(max_fem_solves=8)
    )
    bench_dir = project_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    bench_file = bench_dir / Path(AS_BUILT_BENCHMARK_FILENAME).name

    used_real_link = False
    try:
        os.symlink(outside_file, bench_file)
        used_real_link = True
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if (
                self.name == Path(AS_BUILT_BENCHMARK_FILENAME).name
                and "benchmarks" in self.parts
                and project_root in self.parents
            ):
                return outside_file
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    try:
        solves_before = harness.fem_solves_used
        env = harness.invoke(
            "governance.run_as_built_benchmark",
            {"output_dir": "benchmarks", "n_specimens": 6, "seed": 0},
        )
        assert env.ok is False
        assert env.error_code == "SANDBOX_VIOLATION"
        assert harness.fem_solves_used == solves_before
        assert json.loads(outside_file.read_text(encoding="utf-8")) == {
            "sentinel": True
        }
    finally:
        if used_real_link and bench_file.is_symlink():
            bench_file.unlink()
