"""File hashes in the session ledger and the PROV-O lineage built from both ledgers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from piginot.governance.lineage import (
    FORMAMECH_LD_DOMAIN,
    LINEAGE_JSONLD_CONTEXT,
    build_lineage,
)
from piginot.harness import FormaMechAgentHarness, file_hashes
from piginot.serving.audit_ledger import AuditEventKind, SignedAuditLedger


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def project(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[dict[str, Any]]]:
    """A box, its faces listed, then a finer box: two versions of the mesh."""
    ws = tmp_path_factory.mktemp("lineage") / "ws"
    h = FormaMechAgentHarness(ws)
    assert h.invoke(
        "cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 9.0}
    ).ok
    assert h.invoke("cad.list_faces_3d", {}).ok
    assert h.invoke(
        "cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 7.0}
    ).ok
    ok, errors = h.verify_ledger()
    assert ok, errors
    return ws, h.read_ledger()


def test_a_run_records_the_hash_of_each_file_it_wrote(
    project: tuple[Path, list[dict[str, Any]]],
) -> None:
    ws, entries = project
    first = entries[0]
    assert first["used_files"] == []
    paths = {r["path"]: r for r in first["generated_files"]}
    assert set(first["artifact_paths"]) <= set(paths)
    mesh = paths["study_3d/geometry_3d/preview_3d.json"]
    assert mesh["kind"] == "part_mesh"
    assert mesh["bytes"] > 0 and len(mesh["sha256"]) == 64
    # The last run rewrote it; the newest entry names what is on disk now.
    last = {r["path"]: r for r in entries[-1]["generated_files"]}
    on_disk = ws / "study_3d/geometry_3d/preview_3d.json"
    assert last["study_3d/geometry_3d/preview_3d.json"]["sha256"] == _sha(on_disk)
    assert last["study_3d/geometry_3d/preview_3d.json"]["sha256"] != mesh["sha256"]


def test_a_run_records_the_hash_of_what_it_read_before_it_ran(
    project: tuple[Path, list[dict[str, Any]]],
) -> None:
    _ws, entries = project
    listed = entries[1]
    assert listed["capability"] == "cad.list_faces_3d"
    (used,) = listed["used_files"]
    made = {r["path"]: r["sha256"] for r in entries[0]["generated_files"]}
    assert used["path"] == "study_3d/geometry_3d/preview_3d.json"
    assert used["sha256"] == made[used["path"]]
    assert listed["generated_files"] == []


def test_lineage_links_versions_runs_and_inputs(
    project: tuple[Path, list[dict[str, Any]]],
) -> None:
    ws, entries = project
    doc = build_lineage(ws, entries)
    files = {f["path"]: f for f in doc["files"]}
    mesh = files["study_3d/geometry_3d/preview_3d.json"]
    assert mesh["status"] == "current"
    assert len(mesh["versions"]) == 2
    newest, oldest = mesh["versions"]
    assert newest["made_by"]["index"] == entries[2]["index"]
    assert oldest["used_by_count"] == 1
    assert oldest["used_by"][0]["capability"] == "cad.list_faces_3d"

    graph = {n["@id"]: n for n in doc["jsonld"]["@graph"]}
    new_node = graph[f"urn:sha256:{newest['sha256']}"]
    assert new_node["wasRevisionOf"] == f"urn:sha256:{oldest['sha256']}"
    assert (
        new_node["wasGeneratedBy"] == f"urn:formamech:run:{entries[2]['entry_sha256']}"
    )
    run = graph[f"urn:formamech:run:{entries[1]['entry_sha256']}"]
    assert run["used"] == [f"urn:sha256:{oldest['sha256']}"]
    assert "prov:Activity" in run["@type"]


def test_the_jsonld_uses_prov_and_the_formamech_domain() -> None:
    ctx = LINEAGE_JSONLD_CONTEXT
    assert ctx["prov"] == "http://www.w3.org/ns/prov#"
    assert str(ctx["fm"]).startswith(FORMAMECH_LD_DOMAIN)
    from piginot.certify.passport import CREDIBILITY_PASSPORT_JSONLD_CONTEXT

    # One domain for FormaMech's JSON-LD terms: the passport's.
    assert str(CREDIBILITY_PASSPORT_JSONLD_CONTEXT).startswith(FORMAMECH_LD_DOMAIN)
    for term in ("used", "wasGeneratedBy", "wasDerivedFrom", "wasRevisionOf"):
        assert ctx[term]["@type"] == "@id"


def test_a_file_edited_outside_a_run_is_flagged(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "out").mkdir(parents=True)
    target = ws / "out" / "r.json"
    target.write_text('{"a": 1}', encoding="utf-8")
    entry = {
        "index": 1,
        "capability": "x.make",
        "ok": True,
        "dry_run": False,
        "entry_sha256": "e" * 64,
        "timestamp_utc": "2026-12-21T10:00:00Z",
        "used_files": [],
        "generated_files": file_hashes.hash_project_paths(ws, [("out/r.json", None)]),
    }
    assert build_lineage(ws, [entry])["files"][0]["status"] == "current"
    target.write_text('{"a": 2}', encoding="utf-8")
    doc = build_lineage(ws, [entry])
    assert doc["files"][0]["status"] == "changed_outside_a_run"
    assert doc["summary"]["changed_outside_a_run"] == 1
    target.unlink()
    assert build_lineage(ws, [entry])["files"][0]["status"] == "missing"


def test_entries_from_before_file_hashes_are_never_matched_by_guess(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.json").write_text("{}", encoding="utf-8")
    legacy = {
        "index": 1,
        "capability": "x.make",
        "ok": True,
        "dry_run": False,
        "entry_sha256": "1" * 64,
        "timestamp_utc": "2026-12-01T10:00:00Z",
        "artifact_paths": ["a.json"],
    }
    doc = build_lineage(ws, [legacy])
    (row,) = doc["files"]
    assert row["status"] == "unhashed"
    assert row["versions"] == []
    assert row["unhashed_runs"][0]["entry_sha256"] == "1" * 64
    assert doc["summary"]["runs_with_file_hashes"] == 0


def test_a_signoff_points_at_the_file_version_it_approves(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bundle.json").write_text('{"v": 1}', encoding="utf-8")
    rows = file_hashes.hash_project_paths(ws, [("bundle.json", "surrogate_bundle_3d")])
    entry = {
        "index": 1,
        "capability": "surrogate.train_parametric_3d",
        "ok": True,
        "dry_run": False,
        "entry_sha256": "2" * 64,
        "timestamp_utc": "2026-12-21T10:00:00Z",
        "client": {"kind": "mcp", "name": "claude-code"},
        "used_files": [],
        "generated_files": rows,
    }
    SignedAuditLedger(ws / "hitl-audit-ledger.jsonl").append(
        event_kind=AuditEventKind.VERIFY_RECEIPT,
        bundle_name="bundle",
        mode="hitl-signoff",
        verdict="APPROVED",
        inputs={
            "artifact_sha256": rows[0]["sha256"],
            "reviewer_id": "r1",
            "reviewer_role": "LEAD_STRESS_ENGINEER",
        },
        trust_receipt_sha256="9" * 64,
    )
    SignedAuditLedger(ws / "audit-ledger.jsonl").append(
        event_kind=AuditEventKind.PREDICT,
        bundle_name="bundle",
        mode="fast",
        verdict="SERVED",
        inputs={"load_n": 10.0},
    )
    doc = build_lineage(ws, [entry])
    (sign,) = doc["files"][0]["versions"][0]["signoffs"]
    assert (
        sign["verdict"] == "APPROVED"
        and sign["reviewer_role"] == "LEAD_STRESS_ENGINEER"
    )
    assert doc["summary"]["signoffs"] == 1 and doc["summary"]["audit_events"] == 2
    assert {lg["path"] for lg in doc["ledgers"]} == {
        ".formamech-agent/ledger.jsonl",
        "audit-ledger.jsonl",
        "hitl-audit-ledger.jsonl",
    }
    assert all(lg["chain_intact"] for lg in doc["ledgers"])
    graph = {n["@id"]: n for n in doc["jsonld"]["@graph"]}
    signoffs = [n for n in graph.values() if "fm:Signoff" in n.get("@type", [])]
    assert signoffs[0]["used"] == [f"urn:sha256:{rows[0]['sha256']}"]
    assert graph["urn:formamech:reviewer:r1"]["fm:role"] == "LEAD_STRESS_ENGINEER"
    assert "urn:formamech:agent:mcp:claude-code" in graph


def test_a_tampered_audit_ledger_is_reported(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    led = ws / "audit-ledger.jsonl"
    SignedAuditLedger(led).append(
        event_kind=AuditEventKind.PREDICT,
        bundle_name="b",
        mode="fast",
        verdict="SERVED",
        inputs={},
    )
    led.write_text(led.read_text(encoding="utf-8").replace("SERVED", "REFUSED"))
    doc = build_lineage(ws, [])
    (audit,) = [lg for lg in doc["ledgers"] if lg["kind"] == "audit"]
    assert audit["chain_intact"] is False and audit["errors"]


def test_a_ledger_path_outside_the_project_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    doc = build_lineage(ws, [], audit_ledgers=["../elsewhere.jsonl"])
    (audit,) = [lg for lg in doc["ledgers"] if lg["kind"] == "audit"]
    assert audit["errors"] == ["outside the project"]


def test_large_files_and_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "a.bin").write_bytes(b"a" * 10)
    (tmp_path / "bundle" / "b.bin").write_bytes(b"b" * 10)
    tree = file_hashes.hash_project_path(tmp_path, "bundle")
    assert tree is not None and tree["tree"] is True and tree["bytes"] == 20
    (tmp_path / "bundle" / "b.bin").write_bytes(b"c" * 10)
    again = file_hashes.hash_project_path(tmp_path, "bundle")
    assert again is not None and again["sha256"] != tree["sha256"]

    monkeypatch.setattr(file_hashes, "MAX_HASHED_FILE_BYTES", 5)
    big = file_hashes.hash_project_path(tmp_path, "bundle/a.bin")
    assert big is not None and big["sha256"] is None and big["not_hashed"]
    assert file_hashes.hash_project_path(tmp_path, "nope") is None
    outside = file_hashes.hash_project_path(tmp_path, "../x")
    assert outside is not None and outside["not_hashed"] == "outside the project"


def test_export_lineage_writes_the_graph_to_the_project(
    project: tuple[Path, list[dict[str, Any]]],
) -> None:
    ws, _entries = project
    h = FormaMechAgentHarness.resume(ws)
    env = h.invoke("governance.export_lineage", {})
    assert env.ok, env.error_message
    assert env.result is not None
    out = ws / env.result["jsonld_path"]
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["@context"]["prov"] == "http://www.w3.org/ns/prov#"
    assert any("fm:CapabilityRun" in n.get("@type", []) for n in doc["@graph"])
    assert env.result["summary"]["runs_with_file_hashes"] >= 3
    # The export is itself a run that wrote a hashed file.
    last = h.read_ledger()[-1]
    assert last["generated_files"][0]["sha256"] == _sha(out)
    assert h.verify_ledger()[0]
    refused = h.invoke("governance.export_lineage", {"output_path": "../x.jsonld"})
    assert refused.ok is False
