"""Every run's ledger entry names the project files the call read (see ``tests/read_guard.py``)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from piginot.governance.lineage import build_lineage
from piginot.harness import FormaMechAgentHarness
from piginot.harness.artifacts import (
    BUILTIN_ARTIFACT_IO,
    ArtifactKind,
    ArtifactNeed,
    companion_files,
    needs,
    produces,
)
from piginot.harness.catalog import build_default_registry
from tests import read_guard
from tests.harness_helpers import register_capability


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _last(h: FormaMechAgentHarness) -> dict[str, Any]:
    return h.read_ledger()[-1]


def _used(h: FormaMechAgentHarness) -> dict[str, str]:
    return {str(r["path"]): str(r["sha256"]) for r in _last(h)["used_files"]}


def _step(h: FormaMechAgentHarness, name: str, args: dict[str, Any]) -> Any:
    env = h.invoke(
        "discover.check_plan", {"steps": [{"capability": name, "arguments": args}]}
    )
    assert env.ok, env.error_message
    assert env.result is not None
    return env.result["steps"][0]


def _write(path: Path, doc: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_every_built_in_capability_says_what_it_reads_and_writes() -> None:
    reg = build_default_registry()
    silent = [
        name
        for name in reg.names()
        if reg.get(name)[0].needs is None or reg.get(name)[0].produces is None
    ]
    assert not silent, f"add {silent} to piginot/harness/artifacts.py"
    assert set(BUILTIN_ARTIFACT_IO) == set(reg.names())


# --- files an artefact brings along ------------------------------------------------------------


def test_a_part_counts_with_its_mesh_and_its_loads(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    made = h.invoke("cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 9.0})
    assert made.ok
    wrote = {r["path"]: r.get("kind") for r in _last(h)["generated_files"]}
    assert wrote["study_3d/state_3d.json"] == "loads_and_supports"
    assert "study_3d/geometry_3d/mesh_3d.json" in wrote
    # A preview that went missing does not hide the mesh the call then reads.
    (tmp_path / "study_3d/geometry_3d/preview_3d.json").unlink()
    h.invoke("export.usd_3d", {"output_path": "part.usda"})
    assert "study_3d/geometry_3d/mesh_3d.json" in _used(h)


def test_a_material_manifest_brings_its_weights(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path / "study/active_material.json", {"weights_relpath": "m/w.safetensors"}
    )
    weights = tmp_path / "study/m/w.safetensors"
    kind = ArtifactKind.IDENTIFIED_MATERIAL.value
    rel = manifest.relative_to(tmp_path).as_posix()
    assert companion_files(tmp_path, rel, kind) == []
    weights.parent.mkdir()
    weights.write_bytes(b"w")
    assert companion_files(tmp_path, rel, kind) == ["study/m/w.safetensors"]
    # Nothing outside the project, and nothing from a manifest that cannot be read.
    _write(manifest, {"weights_relpath": "../../w.safetensors"})
    (tmp_path.parent / "w.safetensors").write_bytes(b"w")
    assert companion_files(tmp_path, rel, kind) == []
    manifest.write_text("[1", encoding="utf-8")
    assert companion_files(tmp_path, rel, kind) == []


# --- files that never block a call -------------------------------------------------------------


def test_a_side_input_is_recorded_and_never_blocks(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    seen: list[bool] = []

    def handler(ctx: Any, args: Mapping[str, Any]) -> Mapping[str, Any]:
        brief = ctx.resolve_path("study_3d/design_brief_3d.json")
        seen.append(brief.is_file())
        return {"text": brief.read_text(encoding="utf-8") if brief.is_file() else ""}

    name = register_capability(
        h.registry,
        "discover.side",
        handler,
        needs=needs(ArtifactNeed(ArtifactKind.DESIGN_BRIEF, side_input=True)),
        produces=produces(),
    )
    step = _step(h, name, {})
    assert step["status"] == "ready" and "also_reads" not in step
    assert h.invoke(name, {}).ok and _used(h) == {}
    # Made for another part: still read, so still recorded, and still not in the way.
    brief = _write(tmp_path / "study_3d/design_brief_3d.json", {"geometry_id": "old"})
    _write(tmp_path / "study_3d/geometry_3d/preview_3d.json", {"geometry_id": "new"})
    step = _step(h, name, {})
    assert step["status"] == "ready" and step["needs"] == []
    assert [r["status"] for r in step["also_reads"]] == ["stale"]
    assert h.invoke(name, {}).ok
    assert _used(h) == {"study_3d/design_brief_3d.json": _sha(brief)}
    assert seen == [False, True]


# --- files the arguments do not name -----------------------------------------------------------


def test_a_folder_is_a_3d_bundle_or_a_2d_one(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    schema = {"schema": "formamech.parametric-3d-bundle-v1"}
    _write(tmp_path / "three/bundle.json", schema)
    _write(tmp_path / "three/red_team.json", {})
    _write(tmp_path / "two/bundle.json", {"schema": "piginot-bundle-v1"})
    three = _step(h, "surrogate.inspect_bundle", {"bundle_path": "three"})
    assert [r["path"] for r in three["needs"]] == ["three/bundle.json"]
    assert [r["kind"] for r in three["also_reads"]] == ["red_team_report"]
    two = _step(h, "surrogate.inspect_bundle", {"bundle_path": "two"})
    assert [(r["kind"], r["path"]) for r in two["needs"]] == [
        ("surrogate_bundle", "two")
    ]


def test_the_bundle_schema_matches_the_one_training_writes() -> None:
    from piginot.harness import artifacts
    from piginot.training.parametric_3d_engine import PARAMETRIC_3D_BUNDLE_SCHEMA

    assert artifacts._BUNDLE_3D_SCHEMA == PARAMETRIC_3D_BUNDLE_SCHEMA


def test_a_solve_names_the_material_it_falls_back_to(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    ws = tmp_path / "study_3d"
    _write(ws / "geometry_3d/preview_3d.json", {"geometry_id": "g"})
    _write(ws / "design_brief_3d.json", {"geometry_id": "g"})

    def reads(name: str, **args: Any) -> dict[str, str]:
        rows = _step(h, name, args).get("also_reads", [])
        return {r["kind"]: r["path"] for r in rows}

    solve = "fem.solve_3d_solid"
    brief = {"design_brief": "study_3d/design_brief_3d.json"}
    assert reads(solve) == brief
    assert reads(solve, youngs_modulus_mpa=10.0) == {}
    # The session's material, then the part's own, go before the brief's.
    _write(tmp_path / "found.json", {})
    h._state_kv["active_material_artifact"] = "found.json"
    assert reads(solve) == {"identified_material": "found.json"}
    assert reads(solve, use_active_material=False) == brief
    _write(ws / "active_material.json", {})
    own = {"identified_material": "study_3d/active_material.json"}
    assert reads(solve) == own
    assert reads(solve, material_artifact="other.json") == {}
    snap = "fem.solve_snap_3d"
    assert reads(snap) == {}
    assert reads(snap, use_active_material=True) == {
        "identified_material": "found.json"
    }
    assert reads(snap, workspace_dir="study_3d") == own


def test_a_log_names_its_robot_only_from_inside_the_project(tmp_path: Path) -> None:
    root = tmp_path / "project"
    for name in ("a", "b"):
        _write(root / f"robots/{name}.robot.json", {})
    h = FormaMechAgentHarness(root)
    h._state_kv["last_robot"] = "robots/a.robot.json"

    def robot(log: str) -> str:
        step = _step(h, "robotics.motor_heat", {"log_path": log})
        (row,) = [r for r in step["needs"] if r["kind"] == "robot"]
        return str(row["path"])

    note = '# formamech.joint-log-v1 {"robot_file": "robots/b.robot.json"}\n'
    for file in (root / "run.csv", tmp_path / "run.csv"):
        file.write_text(note, encoding="utf-8")
    assert robot("run.csv") == "robots/b.robot.json"
    assert robot("../run.csv") == "robots/a.robot.json"


def test_an_adopted_candidate_becomes_the_part_of_the_next_steps(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _write(tmp_path / "study_3d/candidates_3d/ranking.json", {})
    env = h.invoke(
        "discover.check_plan",
        {
            "steps": [
                {
                    "capability": "design.adopt_candidate_3d",
                    "arguments": {"candidate_id": "block 1"},
                },
                {"capability": "certify.check_part_3d", "arguments": {}},
            ]
        },
    )
    assert env.ok and env.result is not None
    adopt, check = env.result["steps"]
    assert adopt["produces"][0]["path"] == (
        "study_3d_block-1/geometry_3d/preview_3d.json"
    )
    assert check["status"] == "ready"
    assert {r["status"] for r in check["needs"]} == {"planned"}


def test_an_input_only_another_file_names_is_recorded_as_it_was(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    file = _write(tmp_path / "base/notes.json", {"v": 1})
    before = _sha(file)

    def handler(ctx: Any, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ctx.record_input("base/notes.json", ArtifactKind.TRUST_RECEIPT)
        ctx.record_input("base/gone.json")  # Not there: nothing was read.
        file.write_text("{}", encoding="utf-8")
        ctx.record_input("base/notes.json")  # Again: the first hash stays.
        ctx.record_artifact("base/notes.json")
        if args.get("fail"):
            raise ValueError("no")
        return {}

    name = register_capability(
        h.registry, "discover.follow", handler, needs=needs(), produces=produces()
    )
    assert h.invoke(name, {}).ok
    (row,) = _last(h)["used_files"]
    assert (row["path"], row["sha256"], row["kind"]) == (
        "base/notes.json",
        before,
        "trust_receipt",
    )
    (run,) = [
        n
        for n in build_lineage(tmp_path, h.read_ledger())["jsonld"]["@graph"]
        if n.get("fm:capability") == name
    ]
    assert run["used"] == [f"urn:sha256:{before}"]
    assert run["fm:inputsDeclared"] is True


def test_a_cad_script_from_the_project_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.cad.connectors import CadConnectorRegistry

    class Scripted:
        def generate_step(self, ref: str, params: Any, out: Path) -> Any:
            out.write_text(Path(ref).read_text(encoding="utf-8"), encoding="utf-8")
            return SimpleNamespace(step_sha256=_sha(out), document=dict)

    monkeypatch.setattr(CadConnectorRegistry, "get", lambda self, name: Scripted())
    h = FormaMechAgentHarness(tmp_path)
    script = _write(tmp_path / "bracket.py", {})
    args = {"model_ref": str(script), "output_step": "bracket.step"}
    env = h.invoke("cad.connector_generate", args)
    assert env.ok, env.error_message
    assert _used(h) == {"bracket.py": _sha(script)}


def test_a_refused_run_keeps_what_it_had_read(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _write(tmp_path / "a.json", {})

    def handler(ctx: Any, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ctx.record_input("a.json")
        raise ValueError("no")

    name = register_capability(
        h.registry, "discover.refuse", handler, needs=needs(), produces=produces()
    )
    assert not h.invoke(name, {}).ok
    assert list(_used(h)) == ["a.json"]


def test_a_plan_check_records_the_files_its_verdict_rests_on(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _write(tmp_path / "study_3d/geometry_3d/preview_3d.json", {"geometry_id": "g"})
    _write(tmp_path / "study_3d/state_3d.json", {"draft_revision": "1"})
    _write(tmp_path / "study_3d/design_brief_3d.json", {"geometry_id": "g"})
    _step(h, "identify.simulate_sensor_readings_3d", {})
    assert set(_used(h)) == {
        "study_3d/geometry_3d/preview_3d.json",
        "study_3d/state_3d.json",
        "study_3d/design_brief_3d.json",
    }


# --- calls no other test makes -----------------------------------------------------------------


def test_analyses_of_the_part_name_its_mesh(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(
        "cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 9.0}
    ).ok
    for name in (
        "multiphysics.solve_modal_3d",
        "multiphysics.solve_thermo_mechanical_3d",
    ):
        env = h.invoke(name, {})
        assert env.ok, env.error_message
        assert set(_used(h)) == {
            "study_3d/geometry_3d/preview_3d.json",
            "study_3d/geometry_3d/mesh_3d.json",
        }


def test_a_receipt_and_an_archive_are_named(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    receipt = _write(tmp_path / "receipt.json", {"schema": "x"})
    h.invoke("governance.verify_receipt", {"receipt_path": "receipt.json"})
    assert _used(h) == {"receipt.json": _sha(receipt)}
    _write(tmp_path / "runs/a.json", {})
    h.invoke("ingest.screen_cae_archive", {"archive_dir": "runs"})
    (row,) = _last(h)["used_files"]
    assert row["path"] == "runs" and row["tree"] is True


# --- the guard itself --------------------------------------------------------------------------


@pytest.mark.parametrize("recorded", [True, False])
def test_the_guard_finds_a_read_that_is_not_recorded(
    tmp_path: Path, recorded: bool
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    file = _write(tmp_path / "data/table.json", {"v": 1})

    def handler(ctx: Any, args: Mapping[str, Any]) -> Mapping[str, Any]:
        if recorded:
            ctx.record_input(file)
        own = ctx.resolve_path("data/own.json")
        own.write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
        return {"copy": own.read_text(encoding="utf-8")}  # Its own file: not an input.

    name = register_capability(
        h.registry, "discover.peek", handler, needs=needs(), produces=produces()
    )
    read_guard.take_unrecorded()
    assert h.invoke(name, {}).ok
    found = read_guard.take_unrecorded()
    if recorded:
        assert found == []
    else:
        assert len(found) == 1 and "discover.peek: data/table.json" in found[0]
