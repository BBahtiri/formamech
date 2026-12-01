"""Agent Harness & MCP capability tests for SNAP, PANN admission, and Hyperreduced FEMU."""

from __future__ import annotations

from pathlib import Path

from piginot.harness import FormaMechAgentHarness, HarnessBudget


def test_harness_snap_3d_pann_admission_and_neural_femu_workflow(
    tmp_path: Path,
) -> None:
    harness = FormaMechAgentHarness(
        tmp_path,
        budget=HarnessBudget(max_fem_solves=16),
    )

    # 1) Progressive discovery exposes all three new capabilities
    caps = harness.invoke("discover.capabilities", {"search": "snap"})
    assert caps.ok is True
    names_snap = {c["name"] for c in caps.result["capabilities"]}
    assert "fem.solve_snap_3d" in names_snap

    caps_femu = harness.invoke("discover.capabilities", {"search": "femu"})
    assert caps_femu.ok is True
    names_femu = {c["name"] for c in caps_femu.result["capabilities"]}
    assert "validate.discover_neural_femu" in names_femu

    caps_pann = harness.invoke("discover.capabilities", {"search": "pann"})
    assert caps_pann.ok is True
    names_pann = {c["name"] for c in caps_pann.result["capabilities"]}
    assert "materials.admit_neural_pann" in names_pann

    # 2) Invoke fem.solve_snap_3d with cold comparison
    env_snap = harness.invoke(
        "fem.solve_snap_3d",
        {
            "lx_mm": 14.0,
            "ly_mm": 4.0,
            "lz_mm": 4.0,
            "nx": 2,
            "ny": 1,
            "nz": 1,
            "element_order": 2,
            "compare_cold": True,
        },
    )
    assert env_snap.ok is True, env_snap.error_message
    assert env_snap.result["converged"] is True
    assert env_snap.result["snap_stats"]["neural_proposals_accepted"] >= 1
    assert (tmp_path / "snap_3d_report.json").is_file()

    # 3) Invoke validate.discover_neural_femu -> produces tamper-checked safetensors PANN
    env_femu = harness.invoke(
        "validate.discover_neural_femu",
        {
            "synthetic_target_model": "mooney_rivlin",
            "nx": 3,
            "ny": 2,
            "nz": 2,
            "adam_steps": 10,
            "lbfgs_steps": 4,
            "enrichment_interval": 10,
            "run_admission_check": True,
        },
    )
    assert env_femu.ok is True, env_femu.error_message
    assert env_femu.result["admission_passed"] is True
    assert env_femu.result["validation_tier"] == "UNVALIDATED"
    assert (tmp_path / "discovered_pann.safetensors").is_file()
    assert (tmp_path / "femu_discovery_dossier.json").is_file()

    # 4) Re-authenticate & admit the saved PANN artifact via materials.admit_neural_pann
    env_adm = harness.invoke(
        "materials.admit_neural_pann",
        {
            "artifact_path": "discovered_pann.safetensors",
            "samples": 64,
            "grid": 6,
            "include_check8_mms": False,
        },
    )
    assert env_adm.ok is True, env_adm.error_message
    assert env_adm.result["passed"] is True
    assert env_adm.result["model_name"] == env_femu.result["model_name"]

    # 5) Verify cryptographic session ledger integrity
    ledger_ok, ledger_msg = harness.verify_ledger()
    assert ledger_ok is True, ledger_msg
