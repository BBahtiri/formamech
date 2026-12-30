"""Tests for v0.6 decision contract, challenger selection, and benchmark harness capabilities."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from piginot.certify.decision_contract import (
    DECISION_BENCHMARK_RELPATH,
    DECISION_CONTRACT_FILENAME,
    DECISION_REPORT_RELPATH,
    verify_decision_report,
)
from piginot.certify.load_cycles import MOST_COUNTED
from piginot.certify.part_check import part_check_receipt
from piginot.certify.part_histories import history_receipt
from piginot.certify.requirement_contract import load_case_digest
from piginot.harness import FormaMechAgentHarness
from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
from tests import read_guard


def _write_json(path: Path, doc: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _make_brief(
    *,
    geometry_id: str = "geo-1",
    force_n: list[float] | None = None,
    brief_sha256: str | None = None,
) -> dict[str, Any]:
    load = [-35585.77, 0.0, 0.0] if force_n is None else list(force_n)
    doc: dict[str, Any] = {
        "schema": "formamech.design-brief-3d-v1",
        "geometry_id": geometry_id,
        "faces": [
            {
                "face_tag": "face-0001",
                "role": "clamped",
                "force_n": None,
                "pressure_mpa": None,
            },
            {
                "face_tag": "face-0002",
                "role": "loaded",
                "force_n": load,
                "pressure_mpa": None,
            },
        ],
        "material": {
            "name": "Ti-6Al-4V",
            "youngs_modulus_mpa": 110000.0,
            "poisson_ratio": 0.34,
            "density_g_per_cm3": 4.43,
            "allowable_von_mises_mpa": 880.0,
        },
        "safety_factor_target": 1.5,
    }
    doc["brief_sha256"] = (
        brief_sha256
        if brief_sha256 is not None
        else DesignBrief3D.from_document(doc).brief_sha256
    )
    return doc


def _make_judgements(force_n: list[float] | None = None) -> dict[str, Any]:
    load = [-35585.77, 0.0, 0.0] if force_n is None else list(force_n)
    return {
        "schema": "formamech.design-judgements-3d-v1",
        "load": {"name": "main", "force_n": load},
        "needed_load_n": 80000.0,
        "judge": {
            "family": "bracket",
            "sha256": "a" * 64,
            "band": {"coverage": 0.90},
        },
        "designs": [
            {
                "name": "c1",
                "file": "designs/c1.stl",
                "volume_cm3": 45.0,
                "answered_by": "model",
                "breaks_at_n": {"value": 88000.0, "lower": 76000.0, "upper": 100000.0},
                "doubts": [],
            },
            {
                "name": "c2",
                "file": "designs/c2.stl",
                "volume_cm3": 41.0,
                "answered_by": "model",
                "breaks_at_n": {"value": 82000.0, "lower": 71000.0, "upper": 94000.0},
                "doubts": [],
            },
            {
                "name": "c3",
                "file": "designs/c3.stl",
                "volume_cm3": 50.0,
                "answered_by": "nobody",
                "breaks_at_n": None,
                "doubts": ["different hole layout"],
            },
        ],
    }


def _make_breaking_load_receipt(
    *,
    brief_sha256: str,
    highest_load_factor: float = 2.5,
    highest_load_known: bool = True,
    crack_model: str = "brittle",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "formamech.breaking-load-3d-v1",
        "design_brief_sha256": brief_sha256,
        "settings": {"crack_model": crack_model},
        "findings": {
            "highest_load_factor": highest_load_factor,
            "highest_load_known": highest_load_known,
        },
        "wall_time_s": 120.5,
    }
    doc["receipt_sha256"] = history_receipt(doc)
    return doc


def _make_fatigue_life_receipt(
    *,
    brief_sha256: str,
    cycles_to_break: float = 250000.0,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "formamech.fatigue-life-3d-v1",
        "design_brief_sha256": brief_sha256,
        "settings": {"load_factor": 1.0},
        "findings": {"cycles_to_break": cycles_to_break},
        "wall_time_s": 95.0,
    }
    doc["receipt_sha256"] = history_receipt(doc)
    return doc


def _make_part_check_receipt(
    *,
    brief_sha256: str,
    geometry_id: str = "geo-b",
    safety_factor: float = 2.4,
    net_force_n: list[float] | None = None,
    mass_g: float = 120.0,
    verdict: str = "PASS",
) -> dict[str, Any]:
    force = [0.0, 0.0, -35000.0] if net_force_n is None else list(net_force_n)
    doc: dict[str, Any] = {
        "schema": "formamech.part-check-3d-v1",
        "verdict": verdict,
        "reasons": [],
        "part": {
            "mesh_id": geometry_id,
            "mass_g": mass_g,
            "net_force_n": force,
            "cell_type": "tet4",
        },
        "requirement": {"allowable_von_mises_mpa": 880.0, "corner_radius_mm": 0.05},
        "scenarios": [
            {
                "name": "nominal",
                "load_factor": 1.0,
                "shift_deg": 0.0,
                "converged": True,
                "safety_factor": safety_factor,
                "peak_von_mises_mpa": 880.0 / safety_factor,
                "max_displacement_mm": 0.2,
                "total_strain_energy_mj": 5.0,
            }
        ],
        "peak_stress": {"status": "HOLDS", "may_still_rise_by": 0.01},
        "sharp_corners": [],
        "tier1_25": None,
        "claim": {"verification_tier": "HOLDOUT_VERIFIED"},
        "provenance": {"brief_sha256": brief_sha256, "geometry_id": geometry_id},
        "passport_sha256": "",
        "receipt_excludes": [],
        "wall_time_s": 14.0,
    }
    doc["receipt_sha256"] = part_check_receipt(doc)
    return doc


def test_end_to_end_incremental_flow_and_non_blocking_complete(tmp_path: Path) -> None:
    brief = _make_brief()
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief)
    _write_json(
        tmp_path / "study_3d/results_3d/design_judgements.json", _make_judgements()
    )

    h = FormaMechAgentHarness(tmp_path)
    assert "last_decision_contract" not in h.snapshot().metadata
    assert "last_decision_report" not in h.snapshot().metadata
    env_set = h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "from_judgements": True,
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 2,
            "title": "Select bracket above 80 kN",
        },
    )
    assert env_set.ok, env_set.error_message
    assert env_set.result is not None
    assert env_set.result["contract_path"] == f"study_3d/{DECISION_CONTRACT_FILENAME}"
    assert env_set.result["candidate_count"] == 3
    assert env_set.result["contract"]["load_case_sha256"] == load_case_digest(brief)
    assert "design.select_candidate_3d" in env_set.allowed_next_actions
    assert (tmp_path / "study_3d" / DECISION_CONTRACT_FILENAME).is_file()
    assert (
        h.snapshot().metadata["last_decision_contract"]["contract_sha256"]
        == env_set.result["contract"]["contract_sha256"]
    )
    assert "last_decision_report" not in h.snapshot().metadata

    # Step 1: Advisory pass (no high-fidelity results yet).
    env_adv = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "top_k_model"},
    )
    assert env_adv.ok, env_adv.error_message
    assert env_adv.result is not None
    assert env_adv.result["status"] == "UNRESOLVED"
    assert env_adv.result["evidence_source"] == "none"
    assert len(env_adv.result["recommended_next_verifications"]) == 2
    assert env_adv.result["report_path"] == f"study_3d/{DECISION_REPORT_RELPATH}"
    report_adv = env_adv.result["report"]
    assert verify_decision_report(report_adv) == (True, ())
    assert report_adv["claim"]["numerical_only"] is True
    assert report_adv["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    # c3 was answered_by="nobody" so its model estimate must be untrusted.
    assert report_adv["model_estimates"]["c3"]["trusted"] is False
    # breaking_load_factor must also be derived from load.force_n.
    assert (
        "breaking_load_factor" in report_adv["model_estimates"]["c1"]["qoi_estimates"]
    )

    # Step 2: Follow-up pass with caller-supplied high-fidelity result.
    env_res = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "top_k_model",
            "high_fidelity_results": [
                {
                    "candidate_id": "c1",
                    "qoi_values": {"breaking_load_n": 85000.0},
                    "converged": True,
                    "elapsed_seconds": 150.0,
                }
            ],
        },
    )
    assert env_res.ok, env_res.error_message
    assert env_res.result is not None
    assert env_res.result["status"] == "RESOLVED"
    assert env_res.result["evidence_source"] == "external_table"
    assert env_res.result["best_verified_id"] == "c1"
    assert env_res.result["best_verified_value"] == 85000.0
    assert verify_decision_report(env_res.result["report"]) == (True, ())
    assert "last_decision_contract" in h._state_kv
    assert "last_decision_report" in h._state_kv
    snap_meta = h.snapshot().metadata
    assert (
        snap_meta["last_decision_contract"]["contract_sha256"]
        == env_set.result["contract"]["contract_sha256"]
    )
    assert (
        snap_meta["last_decision_report"]["receipt_sha256"]
        == env_res.result["report"]["receipt_sha256"]
    )
    assert snap_meta["last_decision_report"]["evidence_source"] == "external_table"
    assert h.verify_ledger() == (True, ())

    # Decision contract must NOT block harness.complete().
    snap = h.complete()
    assert snap.state.value == "COMPLETED"
    assert read_guard.take_unrecorded() == []


def test_surrogate_judge_designs_next_actions_includes_decision_contract(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    spec, _ = h.registry.get("surrogate.judge_designs_3d")
    assert "design.set_decision_contract_3d" in h._curated_next(spec)


def test_valid_workspace_receipts_breaking_load_part_check_and_fatigue(
    tmp_path: Path,
) -> None:
    force = [0.0, 0.0, -35000.0]
    brief_main = _make_brief(geometry_id="geo-main", force_n=force)
    brief_a = _make_brief(geometry_id="geo-a", force_n=force)
    brief_b = _make_brief(geometry_id="geo-b", force_n=force)
    brief_c = _make_brief(geometry_id="geo-c", force_n=force)

    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_main)
    _write_json(tmp_path / "cand_a/design_brief_3d.json", brief_a)
    _write_json(
        tmp_path / "cand_a/results_3d/breaking_load.json",
        _make_breaking_load_receipt(
            brief_sha256=brief_a["brief_sha256"],
            highest_load_factor=2.5,
            highest_load_known=True,
        ),
    )
    _write_json(tmp_path / "cand_b/design_brief_3d.json", brief_b)
    _write_json(
        tmp_path / "cand_b/certification_3d/part_check.json",
        _make_part_check_receipt(
            brief_sha256=brief_b["brief_sha256"],
            geometry_id="geo-b",
            safety_factor=2.4,
            net_force_n=force,
            mass_g=120.0,
        ),
    )
    _write_json(tmp_path / "cand_c/design_brief_3d.json", brief_c)
    _write_json(
        tmp_path / "cand_c/results_3d/fatigue_life.json",
        _make_fatigue_life_receipt(
            brief_sha256=brief_c["brief_sha256"],
            cycles_to_break=250000.0,
        ),
    )

    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_a"],
            "objective": "find_best",
            "objective_qoi": "breaking_load_n",
            "max_high_fidelity_solves": 1,
        },
    ).ok

    read_guard.take_unrecorded()
    env_a = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_a": "cand_a"},
        },
    )
    assert env_a.ok, env_a.error_message
    assert env_a.result is not None
    assert env_a.result["status"] == "RESOLVED"
    assert env_a.result["evidence_source"] == "workspace_receipts"
    qois_a = env_a.result["report"]["verified_results"]["cand_a"]["qoi_values"]
    assert qois_a["breaking_load_factor"] == 2.5
    assert qois_a["breaking_load_n"] == 2.5 * 35000.0
    assert read_guard.take_unrecorded() == []
    used_a = {r["path"] for r in h.read_ledger()[-1]["used_files"]}
    assert "cand_a/design_brief_3d.json" in used_a
    assert "cand_a/results_3d/breaking_load.json" in used_a

    # Direct file path mode + part_check.json.
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_b"],
            "objective": "find_best",
            "objective_qoi": "safety_factor",
            "max_high_fidelity_solves": 1,
            "replace": True,
            "change_reason": "Check part_check receipt path",
        },
    ).ok
    env_b = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {
                "cand_b": "cand_b/certification_3d/part_check.json"
            },
        },
    )
    assert env_b.ok, env_b.error_message
    assert env_b.result is not None
    assert env_b.result["status"] == "RESOLVED"
    assert env_b.result["evidence_source"] == "workspace_receipts"
    assert env_b.result["best_verified_value"] == 2.4
    qois_b = env_b.result["report"]["verified_results"]["cand_b"]["qoi_values"]
    assert qois_b["mass_g"] == 120.0
    assert qois_b["max_displacement_mm"] == 0.2
    assert read_guard.take_unrecorded() == []

    # Fatigue receipt + mixed provenance with external table.
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_c", "cand_ext"],
            "objective": "find_best",
            "objective_qoi": "cycles_to_break",
            "max_high_fidelity_solves": 2,
            "replace": True,
            "change_reason": "Check fatigue receipt and mixed provenance",
        },
    ).ok
    env_c = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_c": "cand_c"},
            "high_fidelity_results": [
                {
                    "candidate_id": "cand_ext",
                    "qoi_values": {"cycles_to_break": 150000.0},
                    "converged": True,
                }
            ],
        },
    )
    assert env_c.ok, env_c.error_message
    assert env_c.result is not None
    assert env_c.result["status"] == "RESOLVED"
    assert env_c.result["evidence_source"] == "mixed"
    assert env_c.result["best_verified_id"] == "cand_c"
    assert env_c.result["best_verified_value"] == 250000.0
    assert read_guard.take_unrecorded() == []

    # Incomplete breaking load (highest_load_known=False) stays non-converged.
    brief_inc = _make_brief(geometry_id="geo-i", force_n=force)
    _write_json(tmp_path / "cand_inc/design_brief_3d.json", brief_inc)
    _write_json(
        tmp_path / "cand_inc/results_3d/breaking_load.json",
        _make_breaking_load_receipt(
            brief_sha256=brief_inc["brief_sha256"],
            highest_load_factor=3.0,
            highest_load_known=False,
        ),
    )
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_inc"],
            "objective": "find_best",
            "objective_qoi": "breaking_load_n",
            "max_high_fidelity_solves": 1,
            "replace": True,
            "change_reason": "Check incomplete breaking load",
        },
    ).ok
    env_inc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_inc": "cand_inc"},
        },
    )
    assert env_inc.ok, env_inc.error_message
    assert env_inc.result is not None
    assert env_inc.result["status"] == "UNRESOLVED"
    assert (
        env_inc.result["report"]["verified_results"]["cand_inc"]["converged"] is False
    )
    assert read_guard.take_unrecorded() == []


def test_tampered_and_mismatched_workspace_receipts_rejected(tmp_path: Path) -> None:
    force = [0.0, 0.0, -35000.0]
    brief = _make_brief(geometry_id="geo-main", force_n=force)
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief)

    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_best",
            "objective_qoi": "breaking_load_factor",
            "max_high_fidelity_solves": 1,
        },
    ).ok

    # Tampered breaking_load.json
    brief_t1 = _make_brief(geometry_id="geo-t1", force_n=force)
    bl_tampered = _make_breaking_load_receipt(brief_sha256=brief_t1["brief_sha256"])
    bl_tampered["findings"]["highest_load_factor"] = 99.0
    _write_json(tmp_path / "t_bl/design_brief_3d.json", brief_t1)
    _write_json(tmp_path / "t_bl/results_3d/breaking_load.json", bl_tampered)
    env_bl = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_bl"},
        },
    )
    assert not env_bl.ok
    assert "receipt" in (env_bl.error_message or "").lower()

    # Tampered part_check.json
    brief_t2 = _make_brief(geometry_id="geo-t2", force_n=force)
    pc_tampered = _make_part_check_receipt(
        brief_sha256=brief_t2["brief_sha256"], geometry_id="geo-t2", net_force_n=force
    )
    pc_tampered["scenarios"][0]["safety_factor"] = 99.0
    _write_json(tmp_path / "t_pc/design_brief_3d.json", brief_t2)
    _write_json(tmp_path / "t_pc/certification_3d/part_check.json", pc_tampered)
    env_pc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_pc"},
        },
    )
    assert not env_pc.ok
    assert "receipt" in (env_pc.error_message or "").lower()

    # Brief-mismatched part_check.json
    brief_t3 = _make_brief(geometry_id="geo-t3", force_n=force)
    pc_mismatch = _make_part_check_receipt(
        brief_sha256="9" * 64, geometry_id="geo-t3", net_force_n=force
    )
    _write_json(tmp_path / "t_mm/design_brief_3d.json", brief_t3)
    _write_json(tmp_path / "t_mm/certification_3d/part_check.json", pc_mismatch)
    env_mm = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_mm"},
        },
    )
    assert not env_mm.ok
    assert "brief" in (env_mm.error_message or "").lower()

    # Candidate brief missing brief_sha256 must fail closed for part_check.json
    brief_no_sha = _make_brief(geometry_id="geo-ns", force_n=force)
    saved_ns_sha = brief_no_sha["brief_sha256"]
    del brief_no_sha["brief_sha256"]
    _write_json(tmp_path / "t_ns/design_brief_3d.json", brief_no_sha)
    _write_json(
        tmp_path / "t_ns/certification_3d/part_check.json",
        _make_part_check_receipt(
            brief_sha256=saved_ns_sha, geometry_id="geo-ns", net_force_n=force
        ),
    )
    env_ns = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_ns"},
        },
    )
    assert not env_ns.ok
    assert "brief_sha256" in (env_ns.error_message or "").lower()

    # Mismatched part.mesh_id vs brief geometry_id must fail closed
    brief_gid = _make_brief(geometry_id="geo-expected", force_n=force)
    _write_json(tmp_path / "t_gid/design_brief_3d.json", brief_gid)
    _write_json(
        tmp_path / "t_gid/certification_3d/part_check.json",
        _make_part_check_receipt(
            brief_sha256=brief_gid["brief_sha256"],
            geometry_id="geo-other",
            net_force_n=force,
        ),
    )
    env_gid = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_gid"},
        },
    )
    assert not env_gid.ok
    assert "mesh_id" in (env_gid.error_message or "").lower()

    # Candidate brief load-case mismatch against contract.load_case_sha256
    brief_lc = _make_brief(geometry_id="geo-t4", force_n=[0.0, 0.0, -9000.0])
    _write_json(tmp_path / "t_lc/design_brief_3d.json", brief_lc)
    _write_json(
        tmp_path / "t_lc/results_3d/breaking_load.json",
        _make_breaking_load_receipt(brief_sha256=brief_lc["brief_sha256"]),
    )
    env_lc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_lc"},
        },
    )
    assert not env_lc.ok
    assert "load case" in (env_lc.error_message or "").lower()

    # Ductile breaking load refused
    brief_duc = _make_brief(geometry_id="geo-t5", force_n=force)
    _write_json(tmp_path / "t_duc/design_brief_3d.json", brief_duc)
    _write_json(
        tmp_path / "t_duc/results_3d/breaking_load.json",
        _make_breaking_load_receipt(
            brief_sha256=brief_duc["brief_sha256"], crack_model="ductile"
        ),
    )
    env_duc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_duc"},
        },
    )
    assert not env_duc.ok

    # Tampered fatigue_life.json
    brief_fl = _make_brief(geometry_id="geo-t6", force_n=force)
    fl_tampered = _make_fatigue_life_receipt(brief_sha256=brief_fl["brief_sha256"])
    fl_tampered["findings"]["cycles_to_break"] = 9999999.0
    _write_json(tmp_path / "t_fl/design_brief_3d.json", brief_fl)
    _write_json(tmp_path / "t_fl/results_3d/fatigue_life.json", fl_tampered)
    env_fl = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_fl"},
        },
    )
    assert not env_fl.ok
    assert "receipt" in (env_fl.error_message or "").lower()

    # Tampered candidate brief (force_n mutated without updating brief_sha256)
    brief_tampered_cand = _make_brief(geometry_id="geo-tb", force_n=force)
    orig_tb_sha = brief_tampered_cand["brief_sha256"]
    brief_tampered_cand["faces"][1]["force_n"] = [0.0, 0.0, -10.0]
    _write_json(tmp_path / "t_tb/design_brief_3d.json", brief_tampered_cand)
    _write_json(
        tmp_path / "t_tb/results_3d/breaking_load.json",
        _make_breaking_load_receipt(brief_sha256=orig_tb_sha),
    )
    env_tb = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "t_tb"},
        },
    )
    assert not env_tb.ok
    assert "brief_sha256" in (env_tb.error_message or "").lower()

    # Sandbox escape refused
    env_esc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "../outside/breaking_load.json"},
        },
    )
    assert not env_esc.ok
    assert env_esc.error_code == "SANDBOX_VIOLATION"
    assert read_guard.take_unrecorded() == []


def test_anti_forgery_external_table_and_unverified_policy_refused(
    tmp_path: Path,
) -> None:
    _write_json(tmp_path / "study_3d/design_brief_3d.json", _make_brief())
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1", "c2"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 2,
        },
    ).ok

    # unverified_surrogate must be refused.
    env_bad = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "unverified_surrogate"},
    )
    assert not env_bad.ok

    # Inline forged evidence_source="workspace_receipts" must be stamped external_table.
    env_inline = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "high_fidelity_results": [
                {
                    "candidate_id": "c1",
                    "qoi_values": {"breaking_load_n": 90000.0},
                    "converged": True,
                    "evidence_source": "workspace_receipts",
                }
            ],
        },
    )
    assert env_inline.ok, env_inline.error_message
    assert env_inline.result is not None
    assert env_inline.result["evidence_source"] == "external_table"
    assert (
        env_inline.result["report"]["verified_results"]["c1"]["evidence_source"]
        == "external_table"
    )

    # File-based forged evidence_source must also be stamped external_table and recorded.
    _write_json(
        tmp_path / "inputs/hf.json",
        [
            {
                "candidate_id": "c2",
                "qoi_values": {"breaking_load_n": 92000.0},
                "converged": True,
                "evidence_source": "workspace_receipts",
            }
        ],
    )
    read_guard.take_unrecorded()
    env_file = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "use_prior_report": False,
            "high_fidelity_results_path": "inputs/hf.json",
        },
    )
    assert env_file.ok, env_file.error_message
    assert env_file.result is not None
    assert env_file.result["evidence_source"] == "external_table"
    assert (
        env_file.result["report"]["verified_results"]["c2"]["evidence_source"]
        == "external_table"
    )
    assert "inputs/hf.json" in {r["path"] for r in h.read_ledger()[-1]["used_files"]}
    assert read_guard.take_unrecorded() == []


def test_load_case_drift_refusal_contract_replacement_and_stale_prior_ignored(
    tmp_path: Path,
) -> None:
    brief_v1 = _make_brief(force_n=[0.0, 0.0, -500.0])
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_v1)

    h = FormaMechAgentHarness(tmp_path)
    env_v1 = h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 1,
        },
    )
    assert env_v1.ok, env_v1.error_message
    assert env_v1.result is not None
    rev1_sha = env_v1.result["contract"]["contract_sha256"]

    env_rep1 = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "high_fidelity_results": [
                {
                    "candidate_id": "c1",
                    "qoi_values": {"breaking_load_n": 90000.0},
                    "converged": True,
                }
            ],
        },
    )
    assert env_rep1.ok and env_rep1.result is not None
    assert env_rep1.result["status"] == "RESOLVED"

    # Mutate workspace brief without updating brief_sha256 -> must fail closed.
    brief_tampered_ws = copy.deepcopy(brief_v1)
    brief_tampered_ws["faces"][1]["force_n"] = [0.0, 0.0, -900.0]
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_tampered_ws)

    env_ws_tamper = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "random"},
    )
    assert not env_ws_tamper.ok
    assert "brief_sha256" in (env_ws_tamper.error_message or "").lower()

    # Deleting workspace brief on a load-case-bound contract must refuse.
    (tmp_path / "study_3d/design_brief_3d.json").unlink()
    env_missing_brief = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "random"},
    )
    assert not env_missing_brief.ok
    assert "missing" in (env_missing_brief.error_message or "").lower()

    # Mutate brief load case with valid brief_sha256 -> select_candidate_3d must refuse.
    brief_v2 = copy.deepcopy(brief_v1)
    brief_v2["faces"][1]["force_n"] = [0.0, 0.0, -900.0]
    brief_v2["brief_sha256"] = DesignBrief3D.from_document(brief_v2).brief_sha256
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_v2)

    env_drift = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "random"},
    )
    assert not env_drift.ok
    assert "load case" in (env_drift.error_message or "").lower()

    # Replace without replace=True or without change_reason must refuse.
    assert not h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 1,
        },
    ).ok
    assert not h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 1,
            "replace": True,
            "change_reason": "   ",
        },
    ).ok

    env_v2 = h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 1,
            "replace": True,
            "change_reason": "Load increased to 900 N",
        },
    )
    assert env_v2.ok, env_v2.error_message
    assert env_v2.result is not None
    assert env_v2.result["contract"]["revision"] == 2
    assert env_v2.result["contract"]["supersedes"] == rev1_sha

    # Stale rev-1 report must be ignored automatically.
    env_rep2 = h.invoke(
        "design.select_candidate_3d",
        {"workspace_dir": "study_3d", "policy": "random", "use_prior_report": True},
    )
    assert env_rep2.ok, env_rep2.error_message
    assert env_rep2.result is not None
    assert env_rep2.result["status"] == "UNRESOLVED"
    assert env_rep2.result["evidence_source"] == "none"
    assert env_rep2.result["best_verified_id"] is None
    assert "ignored_incompatible_prior_report" in env_rep2.result["report"]["notes"]
    assert read_guard.take_unrecorded() == []


def test_benchmark_selection_policies_and_check_plan_and_mid_file(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)

    # discover.check_plan compatibility for contract -> select pipeline.
    plan = h.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "design.set_decision_contract_3d",
                    "arguments": {
                        "workspace_dir": "study_3d",
                        "candidates": ["c1", "c2"],
                        "objective": "find_best",
                        "objective_qoi": "breaking_load_n",
                        "max_high_fidelity_solves": 1,
                    },
                },
                {
                    "capability": "design.select_candidate_3d",
                    "arguments": {
                        "workspace_dir": "study_3d",
                        "policy": "challenger_disagreement",
                    },
                },
            ]
        },
    )
    assert plan.ok and plan.result is not None
    step1, step2 = plan.result["steps"]
    assert step1["status"] == "ready"
    assert step2["status"] == "ready"
    assert any(
        r["kind"] == "decision_contract" and r["status"] == "planned"
        for r in step2["needs"]
    )

    # mid_fidelity_estimates_path recorded cleanly by read_guard.
    _write_json(
        tmp_path / "inputs/mid.json",
        [
            {
                "candidate_id": "c1",
                "tier": "mid_fidelity_fem",
                "qoi_estimates": {"breaking_load_n": {"value": 81000.0}},
            },
            {
                "candidate_id": "c2",
                "tier": "mid_fidelity_fem",
                "qoi_estimates": {"breaking_load_n": {"value": 92000.0}},
            },
        ],
    )
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1", "c2"],
            "objective": "find_best",
            "objective_qoi": "breaking_load_n",
            "max_high_fidelity_solves": 1,
        },
    ).ok
    read_guard.take_unrecorded()
    env_mid = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "challenger_disagreement",
            "mid_fidelity_estimates_path": "inputs/mid.json",
        },
    )
    assert env_mid.ok, env_mid.error_message
    assert env_mid.result is not None
    assert env_mid.result["recommended_next_verifications"][0]["candidate_id"] == "c2"
    assert "inputs/mid.json" in {r["path"] for r in h.read_ledger()[-1]["used_files"]}
    assert read_guard.take_unrecorded() == []

    # Benchmark capability (mode="both").
    env_bench = h.invoke(
        "design.benchmark_selection_policies",
        {
            "workspace_dir": "study_3d",
            "mode": "both",
            "n_pools": 4,
            "pool_size": 10,
            "wall_time_budgets_s": [320.0],
            "seed": 0,
        },
    )
    assert env_bench.ok, env_bench.error_message
    assert env_bench.result is not None
    assert (
        env_bench.result["benchmark_path"] == f"study_3d/{DECISION_BENCHMARK_RELPATH}"
    )
    assert env_bench.result["study5"]["solver_winner_name"] == "14_107"
    assert env_bench.result["study5"]["elastic_predictions_available"] is False
    assert env_bench.result["benchmark"]["pool_count"] == 4
    assert (
        env_bench.result["benchmark"]["claim"]["experimental_validation_tier"]
        == "UNVALIDATED"
    )
    assert (tmp_path / "study_3d" / DECISION_BENCHMARK_RELPATH).is_file()
    assert "## Track 1" in env_bench.result["markdown"]
    assert read_guard.take_unrecorded() == []


def test_prior_external_table_upgraded_to_workspace_receipts(tmp_path: Path) -> None:
    force = [-35000.0, 0.0, 0.0]
    brief_main = _make_brief(geometry_id="geo-m", force_n=force)
    brief_c1 = _make_brief(geometry_id="geo-c1", force_n=force)
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_main)
    _write_json(tmp_path / "cand_c1/design_brief_3d.json", brief_c1)
    _write_json(
        tmp_path / "cand_c1/results_3d/breaking_load.json",
        _make_breaking_load_receipt(
            brief_sha256=brief_c1["brief_sha256"],
            highest_load_factor=2.5,
            highest_load_known=True,
        ),
    )

    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_any_above_threshold",
            "objective_qoi": "breaking_load_n",
            "requirements": [{"qoi": "breaking_load_n", "min": 80000.0}],
            "max_high_fidelity_solves": 1,
        },
    ).ok

    env_ext = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "high_fidelity_results": [
                {
                    "candidate_id": "c1",
                    "qoi_values": {"breaking_load_n": 85000.0},
                    "converged": True,
                    "elapsed_seconds": 100.0,
                }
            ],
        },
    )
    assert env_ext.ok and env_ext.result is not None
    assert env_ext.result["status"] == "RESOLVED"
    assert env_ext.result["evidence_source"] == "external_table"
    assert env_ext.result["budget_usage"]["high_fidelity_solves"] == 1

    read_guard.take_unrecorded()
    env_up = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "use_prior_report": True,
            "workspace_verification_paths": {"c1": "cand_c1"},
        },
    )
    assert env_up.ok, env_up.error_message
    assert env_up.result is not None
    assert env_up.result["status"] == "RESOLVED"
    assert env_up.result["evidence_source"] == "workspace_receipts"
    assert env_up.result["best_verified_value"] == 2.5 * 35000.0
    assert env_up.result["budget_usage"]["high_fidelity_solves"] == 1
    assert any(
        s["candidate_id"] == "c1" and s["reason"] == "upgraded_to_workspace_receipt"
        for s in env_up.result["report"]["steps"]
    )
    assert verify_decision_report(env_up.result["report"]) == (True, ())
    assert read_guard.take_unrecorded() == []


def test_fatigue_life_never_breaks_clamps_to_most_counted(tmp_path: Path) -> None:
    force = [0.0, 0.0, -35000.0]
    brief_main = _make_brief(geometry_id="geo-m", force_n=force)
    brief_fl = _make_brief(geometry_id="geo-fl", force_n=force)
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_main)
    _write_json(tmp_path / "cand_fl/design_brief_3d.json", brief_fl)
    fl_doc: dict[str, Any] = {
        "schema": "formamech.fatigue-life-3d-v1",
        "design_brief_sha256": brief_fl["brief_sha256"],
        "settings": {"load_factor": 1.0},
        "findings": {"never_breaks": True},
        "wall_time_s": 88.0,
    }
    fl_doc["receipt_sha256"] = history_receipt(fl_doc)
    _write_json(tmp_path / "cand_fl/results_3d/fatigue_life.json", fl_doc)

    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_fl"],
            "objective": "find_best",
            "objective_qoi": "cycles_to_break",
            "max_high_fidelity_solves": 1,
        },
    ).ok

    read_guard.take_unrecorded()
    env = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_fl": "cand_fl"},
        },
    )
    assert env.ok, env.error_message
    assert env.result is not None
    assert env.result["status"] == "RESOLVED"
    assert env.result["evidence_source"] == "workspace_receipts"
    assert env.result["best_verified_value"] == float(MOST_COUNTED)
    qois = env.result["report"]["verified_results"]["cand_fl"]["qoi_values"]
    assert qois["cycles_to_break"] == float(MOST_COUNTED)
    assert read_guard.take_unrecorded() == []


def test_part_check_non_converged_and_never_cracks_clamping(tmp_path: Path) -> None:
    force = [0.0, 0.0, -35000.0]
    brief_main = _make_brief(geometry_id="geo-m", force_n=force)
    brief_nc = _make_brief(geometry_id="geo-nc", force_n=force)
    brief_inf = _make_brief(geometry_id="geo-inf", force_n=force)
    _write_json(tmp_path / "study_3d/design_brief_3d.json", brief_main)

    # Non-converged nominal scenario with part.mass_g present must stay converged=False.
    pc_nc = _make_part_check_receipt(
        brief_sha256=brief_nc["brief_sha256"],
        geometry_id="geo-nc",
        net_force_n=force,
        mass_g=120.0,
    )
    pc_nc["scenarios"][0]["converged"] = False
    pc_nc["receipt_sha256"] = part_check_receipt(pc_nc)
    _write_json(tmp_path / "cand_nc/design_brief_3d.json", brief_nc)
    _write_json(tmp_path / "cand_nc/certification_3d/part_check.json", pc_nc)

    # never_cracks=True on nominal scenario must clamp cycles_until_crack to MOST_COUNTED.
    pc_inf = _make_part_check_receipt(
        brief_sha256=brief_inf["brief_sha256"],
        geometry_id="geo-inf",
        net_force_n=force,
        mass_g=120.0,
    )
    pc_inf["scenarios"][0]["never_cracks"] = True
    pc_inf["receipt_sha256"] = part_check_receipt(pc_inf)
    _write_json(tmp_path / "cand_inf/design_brief_3d.json", brief_inf)
    _write_json(tmp_path / "cand_inf/certification_3d/part_check.json", pc_inf)

    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_nc"],
            "objective": "find_best",
            "objective_qoi": "mass_g",
            "max_high_fidelity_solves": 1,
        },
    ).ok
    read_guard.take_unrecorded()
    env_nc = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_nc": "cand_nc"},
        },
    )
    assert env_nc.ok and env_nc.result is not None
    assert env_nc.result["status"] == "UNRESOLVED"
    nc_res = env_nc.result["report"]["verified_results"]["cand_nc"]
    assert nc_res["converged"] is False
    assert "nominal" in nc_res["failure_reason"].lower()

    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["cand_inf"],
            "objective": "find_best",
            "objective_qoi": "cycles_until_crack",
            "max_high_fidelity_solves": 1,
            "replace": True,
            "change_reason": "Verify never_cracks clamping",
        },
    ).ok
    env_inf = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"cand_inf": "cand_inf"},
        },
    )
    assert env_inf.ok and env_inf.result is not None
    assert env_inf.result["status"] == "RESOLVED"
    assert env_inf.result["best_verified_value"] == float(MOST_COUNTED)
    assert read_guard.take_unrecorded() == []


def test_receipt_targets_does_not_escape_workspace_root_named_results_3d(
    tmp_path: Path,
) -> None:
    # Decoy invalid brief sitting one level above workspace_root.
    (tmp_path / "design_brief_3d.json").write_text("{not-json", encoding="utf-8")
    ws_root = tmp_path / "results_3d"
    bl_doc = _make_breaking_load_receipt(
        brief_sha256="1" * 64, highest_load_factor=2.0, highest_load_known=True
    )
    _write_json(ws_root / "breaking_load.json", bl_doc)

    h = FormaMechAgentHarness(ws_root)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": ".",
            "candidates": ["c1"],
            "objective": "find_best",
            "objective_qoi": "breaking_load_factor",
            "max_high_fidelity_solves": 1,
        },
    ).ok
    read_guard.take_unrecorded()
    env = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": ".",
            "policy": "random",
            "workspace_verification_paths": {"c1": "breaking_load.json"},
        },
    )
    assert env.ok, env.error_message
    assert env.result is not None
    assert env.result["status"] == "RESOLVED"
    assert env.result["best_verified_value"] == 2.0
    used_paths = {r["path"] for r in h.read_ledger()[-1]["used_files"]}
    assert "breaking_load.json" in used_paths
    assert read_guard.take_unrecorded() == []


def test_standalone_fatigue_life_checks_load_factor_and_clamps_most_counted(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "design.set_decision_contract_3d",
        {
            "workspace_dir": "study_3d",
            "candidates": ["c1"],
            "objective": "find_best",
            "objective_qoi": "cycles_to_break",
            "max_high_fidelity_solves": 1,
        },
    ).ok

    # Standalone fatigue_life.json with load_factor != 1.0 must fail closed.
    bad_fl: dict[str, Any] = {
        "schema": "formamech.fatigue-life-3d-v1",
        "design_brief_sha256": "1" * 64,
        "settings": {"load_factor": 2.0},
        "findings": {"cycles_to_break": 50000.0},
        "wall_time_s": 10.0,
    }
    bad_fl["receipt_sha256"] = history_receipt(bad_fl)
    _write_json(tmp_path / "cand_bad/results_3d/fatigue_life.json", bad_fl)
    env_bad = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "cand_bad"},
        },
    )
    assert not env_bad.ok
    assert "load_factor" in (env_bad.error_message or "").lower()

    # Standalone fatigue_life.json with cycles_to_break > MOST_COUNTED must clamp.
    huge_fl = _make_fatigue_life_receipt(
        brief_sha256="1" * 64, cycles_to_break=float(MOST_COUNTED) * 100.0
    )
    _write_json(tmp_path / "cand_huge/results_3d/fatigue_life.json", huge_fl)
    read_guard.take_unrecorded()
    env_huge = h.invoke(
        "design.select_candidate_3d",
        {
            "workspace_dir": "study_3d",
            "policy": "random",
            "workspace_verification_paths": {"c1": "cand_huge"},
        },
    )
    assert env_huge.ok, env_huge.error_message
    assert env_huge.result is not None
    assert env_huge.result["status"] == "RESOLVED"
    assert env_huge.result["best_verified_value"] == float(MOST_COUNTED)
    assert read_guard.take_unrecorded() == []
