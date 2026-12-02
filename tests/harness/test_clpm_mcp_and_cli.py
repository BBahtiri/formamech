"""Integration tests for CLPM Harness, MCP JSON-RPC, HITL signoff, and CLI execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piginot.cli import EXIT_OK, EXIT_REFUSED, EXIT_SCIENTIFIC_REFUSED
from piginot.cli import main as cli_main
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.governance.hitl_signoff import (
    HandCalculationSanityCheck,
    ReviewerRole,
    create_hitl_signoff,
)
from piginot.mcp_server import FormaMechMcpServer
from piginot.serving.audit_ledger import AuditEventKind, SignedAuditLedger
from piginot.store.dataset_3d import (
    DatasetSplit,
    ShardedMeshDataset3D,
    ShardedRecord3D,
)


def _record(rec_id: str, lx: float, split: DatasetSplit) -> ShardedRecord3D:
    mesh = make_brick_tet4_mesh(lx, 8.0, 8.0, nx=2, ny=1, nz=1)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    return ShardedRecord3D(
        record_id=rec_id,
        mesh_id=mesh.mesh_id,
        split=split,
        parameters=(lx,),
        nodes_mm=nodes,
        cells=cells,
        displacement_mm=0.01 * nodes,
        metadata={"lx": lx},
    )


def _record_json(rec: ShardedRecord3D) -> dict[str, object]:
    return {
        "record_id": rec.record_id,
        "mesh_id": rec.mesh_id,
        "split": rec.split.value,
        "parameters": list(rec.parameters),
        "nodes_mm": rec.nodes_mm.tolist(),
        "cells": rec.cells.tolist(),
        "displacement_mm": rec.displacement_mm.tolist(),
        "metadata": dict(rec.metadata),
    }


def _seed_clpm_workspace(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    ckpt_v1 = ws / "ckpt-v1"
    ckpt_v1.mkdir()
    (ckpt_v1 / "weights.json").write_text('{"version": 1}\n', encoding="utf-8")

    cand_v2 = ws / "candidate-v2"
    cand_v2.mkdir()
    (cand_v2 / "weights.json").write_text('{"version": 2}\n', encoding="utf-8")

    ledger = SignedAuditLedger(ws / "audit-ledger.jsonl")
    ledger.append(
        event_kind=AuditEventKind.FEM_FALLBACK,
        bundle_name="ckpt-v1",
        mode="certified",
        verdict="FALLBACK_SOLVED",
        inputs={"lx": 25.0},
    )
    ds = ShardedMeshDataset3D(ws / "dataset-3d")
    ds.append_records(
        [
            _record("tr-0", 16.0, DatasetSplit.TRAIN),
            _record("ho-0", 30.0, DatasetSplit.HOLDOUT),
            _record("ho-1", 32.0, DatasetSplit.HOLDOUT),
        ]
    )


def test_clpm_harness_and_mcp_governance_rollback_hitl_and_promotion(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "clpm_mcp_ws"
    _seed_clpm_workspace(ws)

    fb1 = _record("fb-001", 25.0, DatasetSplit.TRAIN)
    fb2 = _record("fb-002", 26.5, DatasetSplit.TRAIN)
    (ws / "fb1.json").write_text(
        json.dumps({"records": [_record_json(fb1)]}), encoding="utf-8"
    )
    (ws / "fb2.json").write_text(
        json.dumps({"records": [_record_json(fb2)]}), encoding="utf-8"
    )

    mcp = FormaMechMcpServer(ws)
    mcp.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    harness = mcp.harness

    # 1) Query fallback backlog (ZERO_SOLVE)
    qf = harness.invoke(
        "governance.continual_query_fallbacks",
        {"ledger_path": "audit-ledger.jsonl", "min_fallbacks_to_trigger": 1},
    )
    assert qf.ok is True
    assert qf.result is not None
    assert qf.result["ledger_valid"] is True
    assert qf.result["fallback_count"] == 1
    assert qf.result["ready_for_cycle"] is True

    # 2) Dry-run validates arguments without consuming training budget or creating workdir
    dry = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "cycle-dry",
            "active_checkpoint_dir": "ckpt-v1",
            "solved_fallbacks_path": "fb1.json",
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.048,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.04,
            },
        },
        dry_run=True,
    )
    assert dry.ok is True
    assert dry.dry_run is True
    assert harness.training_epochs_used == 0
    assert not (ws / "clpm-workdir").exists()

    # 3) Regressing shadow -> ROLLED_BACK fail-closed
    rb = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "cycle-regress",
            "active_checkpoint_dir": "ckpt-v1",
            "solved_fallbacks_path": "fb1.json",
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.14,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.04,
            },
        },
    )
    assert rb.ok is True
    assert rb.result is not None
    assert rb.result["promoted"] is False
    assert rb.result["state"] == "ROLLED_BACK"
    assert rb.receipt_sha256 == rb.result["receipt_sha256"]
    assert (
        Path(rb.result["active_checkpoint_dir"]).resolve() == (ws / "ckpt-v1").resolve()
    )

    # 4) Clean shadow requiring HITL signoff WITHOUT signoff -> fail-closed refusal
    no_hitl = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "cycle-needs-hitl",
            "active_checkpoint_dir": "ckpt-v1",
            "solved_fallbacks_path": "fb2.json",
            "shadow_candidate_dir": "candidate-v2",
            "require_hitl_signoff": True,
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.048,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            },
        },
    )
    assert no_hitl.ok is False
    assert no_hitl.error_code == "INVALID_STATE_TRANSITION"

    # 5) Tampered HITL signoff -> fail-closed refusal
    valid_sig = create_hitl_signoff(
        artifact_id="cycle-promote",
        artifact_sha256="b" * 64,
        reviewer_id="lead-eng-01",
        reviewer_role=ReviewerRole.LEAD_STRESS_ENGINEER,
        approved=True,
        decision_note="Hand-calc verified bending stress within 4%",
        hand_calc=HandCalculationSanityCheck(
            hand_calc_note="Euler-Bernoulli tip stress",
            hand_calc_value=42.0,
            model_predicted_value=43.2,
            unit="MPa",
        ),
    )
    tampered_sig = valid_sig.document()
    tampered_sig["reviewer_id"] = "spoofed-reviewer"
    (ws / "bad_sig.json").write_text(json.dumps(tampered_sig), encoding="utf-8")
    bad_hitl = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "cycle-bad-hitl",
            "active_checkpoint_dir": "ckpt-v1",
            "solved_fallbacks_path": "fb2.json",
            "shadow_candidate_dir": "candidate-v2",
            "require_hitl_signoff": True,
            "hitl_signoff_path": "bad_sig.json",
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.048,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            },
        },
    )
    assert bad_hitl.ok is False
    assert bad_hitl.error_code == "INVALID_STATE_TRANSITION"

    # 6) Valid signed HITL record via MCP JSON-RPC -> PROMOTED atomically!
    (ws / "good_sig.json").write_text(
        json.dumps(valid_sig.document()), encoding="utf-8"
    )

    prom_resp = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "invoke_capability",
                "arguments": {
                    "capability": "governance.continual_run_cycle",
                    "arguments": {
                        "cycle_id": "cycle-promote",
                        "active_checkpoint_dir": "ckpt-v1",
                        "solved_fallbacks_path": "fb2.json",
                        "shadow_candidate_dir": "candidate-v2",
                        "require_hitl_signoff": True,
                        "hitl_signoff_path": "good_sig.json",
                        "shadow_evaluation": {
                            "holdout_error_active": 0.05,
                            "holdout_error_shadow": 0.048,
                            "fallback_error_active": 0.20,
                            "fallback_error_shadow": 0.03,
                        },
                    },
                },
            },
        }
    )
    assert prom_resp is not None
    assert prom_resp["result"]["isError"] is False
    sc = prom_resp["result"]["structuredContent"]
    assert sc["ok"] is True
    assert sc["result"]["promoted"] is True
    assert sc["result"]["state"] == "PROMOTED"
    promoted_dir = Path(sc["result"]["active_checkpoint_dir"])
    assert json.loads((promoted_dir / "weights.json").read_text(encoding="utf-8")) == {
        "version": 2
    }

    # Verify both SignedAuditLedger AND Harness ledger chains remain intact
    ledger_ok, _ = SignedAuditLedger(ws / "audit-ledger.jsonl").verify_chain()
    assert ledger_ok is True
    h_ok, h_errs = mcp.harness.verify_ledger()
    assert h_ok is True and h_errs == ()

    # 7) Sandbox escape & cycle_id path traversal refused fail-closed
    esc = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "cycle-esc",
            "active_checkpoint_dir": "../../outside",
            "solved_fallbacks_path": "fb1.json",
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.04,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            },
        },
    )
    assert esc.ok is False and esc.error_code == "SANDBOX_VIOLATION"

    trav = harness.invoke(
        "governance.continual_run_cycle",
        {
            "cycle_id": "../escape",
            "active_checkpoint_dir": "ckpt-v1",
            "solved_fallbacks_path": "fb1.json",
            "shadow_evaluation": {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.04,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            },
        },
    )
    assert trav.ok is False and trav.error_code == "INVALID_ARGUMENTS"


def test_clpm_cli_query_fallbacks_and_run_cycle_with_staging_dataset(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "clpm_cli_ws"
    _seed_clpm_workspace(ws)

    # Stage fallback records in a ShardedMeshDataset3D directory
    staging_ds = ShardedMeshDataset3D(ws / "fb-staging")
    staging_ds.append_records([_record("fb-stage-1", 27.0, DatasetSplit.TRAIN)])

    qf_out = ws / "qf.json"
    assert (
        cli_main(
            [
                "continual",
                "query-fallbacks",
                "--ledger",
                str(ws / "audit-ledger.jsonl"),
                "--output",
                str(qf_out),
            ]
        )
        == EXIT_OK
    )
    assert json.loads(qf_out.read_text(encoding="utf-8"))["fallback_count"] == 1

    # Regressing cycle -> EXIT_SCIENTIFIC_REFUSED
    eval_bad = ws / "eval_bad.json"
    eval_bad.write_text(
        json.dumps(
            {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.12,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "continual",
                "run-cycle",
                "--cycle-id",
                "cli-rb",
                "--active-checkpoint",
                str(ws / "ckpt-v1"),
                "--ledger",
                str(ws / "audit-ledger.jsonl"),
                "--dataset",
                str(ws / "dataset-3d"),
                "--workdir",
                str(ws / "clpm-out"),
                "--fallback-dataset",
                str(ws / "fb-staging"),
                "--shadow-evaluation",
                str(eval_bad),
            ]
        )
        == EXIT_SCIENTIFIC_REFUSED
    )

    # Clean cycle -> EXIT_OK
    eval_good = ws / "eval_good.json"
    eval_good.write_text(
        json.dumps(
            {
                "holdout_error_active": 0.05,
                "holdout_error_shadow": 0.049,
                "fallback_error_active": 0.20,
                "fallback_error_shadow": 0.03,
            }
        ),
        encoding="utf-8",
    )
    res_out = ws / "promoted.json"
    assert (
        cli_main(
            [
                "continual",
                "run-cycle",
                "--cycle-id",
                "cli-promote",
                "--active-checkpoint",
                str(ws / "ckpt-v1"),
                "--ledger",
                str(ws / "audit-ledger.jsonl"),
                "--dataset",
                str(ws / "dataset-3d"),
                "--workdir",
                str(ws / "clpm-out"),
                "--fallback-dataset",
                str(ws / "fb-staging"),
                "--shadow-candidate",
                str(ws / "candidate-v2"),
                "--shadow-evaluation",
                str(eval_good),
                "--output",
                str(res_out),
            ]
        )
        == EXIT_OK
    )
    assert json.loads(res_out.read_text(encoding="utf-8"))["promoted"] is True

    # Tampered ledger -> query-fallbacks fails closed with EXIT_REFUSED
    led_p = ws / "audit-ledger.jsonl"
    led_p.write_text(
        led_p.read_text(encoding="utf-8").replace("FALLBACK_SOLVED", "TAMPERED"),
        encoding="utf-8",
    )
    assert (
        cli_main(["continual", "query-fallbacks", "--ledger", str(led_p)])
        == EXIT_REFUSED
    )
