"""Mesh-size sensitivity check for parametric 3D bundles: protocol, verdicts, sidecar, FMU."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.cad.parametric_3d import sample_parametric_cad_3d_doe
from piginot.export import export_parametric_3d_to_fmu
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.reference_solvers import CALCULIX_ENV_VAR
from piginot.training.parametric_3d_bundle_info import (
    DISCRETIZATION_NAME,
    inspect_parametric_3d_bundle,
    read_discretization_check,
    write_discretization_check,
)
from piginot.training.parametric_3d_discretization import (
    DiscretizationCheckConfig,
    DiscretizationVerdict,
    TetMeshInterpolator,
    _assess,
    check_parametric_3d_discretization,
)
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    load_parametric_3d_bundle,
)
from tests.fem.test_reference_solvers import _fake_ccx

# --- point location and interpolation ------------------------------------------------------


def _quadratic(x: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            x[:, 0] ** 2 + x[:, 1] * x[:, 2],
            3.0 * x[:, 1] ** 2 - x[:, 0],
            x[:, 2] ** 2 + x[:, 0] * x[:, 1] + 1.0,
        ],
        axis=1,
    )


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Parametric3DBundle]:
    ws = tmp_path_factory.mktemp("p3d-disc-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=64))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 2, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws / "bundle", load_parametric_3d_bundle(ws / "bundle")


def test_tet10_interpolation_is_exact_for_quadratic_fields(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    bundle = trained[1]
    inst = sample_parametric_cad_3d_doe(
        bundle.spec, count=1, seed_offset=101
    ).instances[0]
    mesh = inst.imported.mesh
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    # The corner-tetrahedron location is exact only if midside nodes sit on straight edges.
    for slot, (a, b) in enumerate(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))):
        mid = 0.5 * (nodes[cells[:, a]] + nodes[cells[:, b]])
        assert np.abs(nodes[cells[:, 4 + slot]] - mid).max() < 1.0e-9

    centroids = nodes[cells[:, :4]].mean(axis=1)
    rng = np.random.default_rng(3)
    points = centroids[rng.choice(len(centroids), 60, replace=False)]
    interpolator = TetMeshInterpolator(mesh)
    cell_ids, bary = interpolator.locate(points)
    assert (cell_ids >= 0).all()
    values = interpolator.interpolate(_quadratic(nodes), cell_ids, bary)
    assert np.abs(values - _quadratic(points)).max() < 1.0e-9


def test_tet4_interpolation_is_exact_for_linear_fields() -> None:
    mesh = make_brick_tet4_mesh(2.0, 1.0, 1.0, 2, 1, 1)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)

    def linear(x: np.ndarray) -> np.ndarray:
        return np.stack(
            [2.0 * x[:, 0] - x[:, 1], x[:, 2] + 0.5, x[:, 0] + x[:, 1]], axis=1
        )

    points = np.array([[0.3, 0.2, 0.7], [1.6, 0.9, 0.1], [1.0, 0.5, 0.5]])
    interpolator = TetMeshInterpolator(mesh)
    cell_ids, bary = interpolator.locate(points)
    assert (cell_ids >= 0).all()
    out = interpolator.interpolate(linear(nodes), cell_ids, bary)
    assert np.abs(out - linear(points)).max() < 1.0e-12


def test_points_outside_the_mesh_are_reported_not_extrapolated() -> None:
    mesh = make_brick_tet4_mesh(1.0, 1.0, 1.0, 1, 1, 1)
    interpolator = TetMeshInterpolator(mesh)
    cell_ids, _ = interpolator.locate(np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]]))
    assert cell_ids[0] >= 0
    assert cell_ids[1] == -1


# --- protocol validation --------------------------------------------------------------------


def test_config_adds_the_bundle_mesh_and_needs_a_finer_one() -> None:
    cfg = DiscretizationCheckConfig(mesh_scales=(1.5, 0.7))
    assert cfg.mesh_scales == (1.5, 1.0, 0.7)
    with pytest.raises(ValueError, match="below 1.0"):
        DiscretizationCheckConfig(mesh_scales=(1.0, 1.5))
    with pytest.raises(ValueError, match="distinct"):
        DiscretizationCheckConfig(mesh_scales=(0.7, 0.7, 1.0))
    with pytest.raises(ValueError, match="0.4..2.5"):
        DiscretizationCheckConfig(mesh_scales=(0.1, 1.0))
    with pytest.raises(ValueError, match="holdout_count"):
        DiscretizationCheckConfig(holdout_count=0)
    with pytest.raises(ValueError, match="max_reference_drift"):
        DiscretizationCheckConfig(max_reference_drift=0.0)


# --- verdict logic on synthetic records -----------------------------------------------------


def _mesh(
    size: float,
    *,
    accepted: bool = True,
    converged: bool = True,
    error: float | None = 0.05,
    drift: float | None = None,
) -> dict[str, Any]:
    return {
        "mesh_size_mm": size,
        "fem": {"converged": converged, "error": None if converged else "diverged"},
        "surrogate": {
            "accepted": accepted,
            "reason": "accepted" if accepted else "OOD",
        },
        "field_relative_l2": {
            "surrogate_vs_same_mesh_fem": error,
            "fem_vs_finest_fem": drift,
        },
    }


def _design(
    *,
    spread: float | None = 0.01,
    drift: float | None = 0.01,
    error: float | None = 0.05,
    meshes: list[dict[str, Any]] | None = None,
    probes: int = 100,
) -> dict[str, Any]:
    return {
        "instance_id": "d0",
        "probe_count": probes,
        "probe_note": None if probes >= 10 else "centroids fall outside",
        "surrogate_spread": spread,
        "surrogate_error_at_spec_mesh": error,
        "reference_drift_at_spec_mesh": drift,
        "meshes": meshes or [_mesh(15.0), _mesh(10.0), _mesh(7.0)],
    }


CFG = DiscretizationCheckConfig()


def test_a_quiet_design_is_mesh_stable() -> None:
    verdict, findings, summary = _assess([_design()], CFG)
    assert verdict is DiscretizationVerdict.MESH_STABLE
    assert findings == ()
    assert summary["tested_mesh_sizes_mm"] == [7.0, 10.0, 15.0]
    assert summary["worst_reference_drift_at_spec_mesh"] == pytest.approx(0.01)


def test_surrogate_movement_between_meshes_is_mesh_sensitive() -> None:
    verdict, findings, _ = _assess([_design(spread=0.2)], CFG)
    assert verdict is DiscretizationVerdict.MESH_SENSITIVE
    assert "moves 0.2" in findings[0]


def test_a_refusal_on_one_mesh_is_mesh_sensitive() -> None:
    meshes = [_mesh(15.0), _mesh(10.0), _mesh(7.0, accepted=False)]
    verdict, findings, _ = _assess([_design(meshes=meshes)], CFG)
    assert verdict is DiscretizationVerdict.MESH_SENSITIVE
    assert any("refused" in f and "7 mm" in f for f in findings)


def test_a_moving_reference_is_reported_as_not_converged() -> None:
    verdict, findings, _ = _assess([_design(drift=0.2, error=0.3)], CFG)
    assert verdict is DiscretizationVerdict.REFERENCE_NOT_CONVERGED
    assert any("finest mesh" in f for f in findings)


def test_reference_noise_above_the_surrogate_error_is_called_out() -> None:
    verdict, findings, summary = _assess([_design(drift=0.04, error=0.02)], CFG)
    assert verdict is DiscretizationVerdict.MESH_STABLE
    assert summary["designs_where_reference_noise_exceeds_surrogate_error"] == 1
    assert any("more than the surrogate error" in f for f in findings)


def test_unsolved_meshes_make_the_check_incomplete_and_outrank_everything() -> None:
    meshes = [_mesh(15.0), _mesh(10.0, converged=False), _mesh(7.0)]
    verdict, findings, _ = _assess([_design(meshes=meshes, spread=0.5, drift=0.5)], CFG)
    assert verdict is DiscretizationVerdict.INCOMPLETE
    assert "did not converge" in findings[0]
    verdict, findings, _ = _assess([_design(probes=3)], CFG)
    assert verdict is DiscretizationVerdict.INCOMPLETE
    assert "probe points" in findings[0]


# --- the real thing on a small bundle -------------------------------------------------------


@pytest.fixture(scope="module")
def checked(trained: tuple[Path, Parametric3DBundle]) -> Any:
    return check_parametric_3d_discretization(
        trained[1], config=DiscretizationCheckConfig(holdout_count=1)
    )


def test_check_remeshes_solves_and_compares_on_common_points(checked: Any) -> None:
    doc = checked.document()
    assert doc["bundle_hash"] == checked.bundle_hash
    assert doc["spec_mesh_size_mm"] == pytest.approx(10.0)
    assert doc["claim_effect"].startswith("none")
    assert "not experimental validation" in doc["scope"]
    (design,) = doc["designs"]
    sizes = [m["mesh_size_mm"] for m in design["meshes"]]
    assert sizes == pytest.approx([15.0, 10.0, 7.0])
    nodes = [m["node_count"] for m in design["meshes"]]
    assert nodes == sorted(nodes)  # finer mesh, more nodes
    assert design["probe_count"] >= 10
    for mesh in design["meshes"]:
        assert mesh["fem"]["converged"] is True
        assert mesh["surrogate"]["accepted"] in (True, False)
    finest = design["meshes"][-1]["field_relative_l2"]
    assert (
        finest["fem_vs_finest_fem"] is None
    )  # the reference is not compared with itself
    assert design["meshes"][0]["field_relative_l2"]["fem_vs_finest_fem"] > 0.0
    assert design["reference_drift_at_spec_mesh"] == pytest.approx(
        design["meshes"][1]["field_relative_l2"]["fem_vs_finest_fem"]
    )
    # The report is canonical JSON: no NaN, no infinity.
    json.dumps(doc, allow_nan=False)
    assert checked.passed is (checked.verdict is DiscretizationVerdict.MESH_STABLE)


def test_report_names_the_built_in_solver_by_default(checked: Any) -> None:
    ref = checked.document()["reference_solver"]
    assert ref["id"] == "formamech-fem-3d"
    assert ref["independent_of_training_solver"] is False


def test_check_is_reproducible(
    trained: tuple[Path, Parametric3DBundle], checked: Any
) -> None:
    again = check_parametric_3d_discretization(
        trained[1], config=DiscretizationCheckConfig(holdout_count=1)
    )
    assert again.report_hash == checked.report_hash


def test_dof_and_solve_guards_run_before_the_first_solve(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    seen: list[int] = []

    def refuse(n_dofs: int) -> None:
        seen.append(n_dofs)
        raise RuntimeError("too big")

    with pytest.raises(RuntimeError, match="too big"):
        check_parametric_3d_discretization(
            trained[1],
            config=DiscretizationCheckConfig(holdout_count=1),
            dof_guard=refuse,
        )
    assert seen and all(n % 3 == 0 for n in seen)

    counts: list[int] = []
    check_parametric_3d_discretization(
        trained[1],
        config=DiscretizationCheckConfig(holdout_count=1, mesh_scales=(0.8, 1.0)),
        solve_guard=counts.append,
    )
    assert counts == [2]


# --- sidecar, harness, inspection, FMU ------------------------------------------------------


def test_sidecar_is_bound_to_its_bundle(
    trained: tuple[Path, Parametric3DBundle], checked: Any, tmp_path: Path
) -> None:
    out = tmp_path / "bundle"
    shutil.copytree(trained[0], out)
    assert read_discretization_check(out, bundle_hash=trained[1].bundle_hash)[0] is None
    write_discretization_check(out, checked.document())
    doc, note = read_discretization_check(out, bundle_hash=trained[1].bundle_hash)
    assert doc is not None and note is None
    other, why = read_discretization_check(out, bundle_hash="0" * 64)
    assert other is None and why == "discretization check belongs to a different bundle"
    (out / DISCRETIZATION_NAME).write_text("{not json", encoding="utf-8")
    _, why = read_discretization_check(out, bundle_hash=trained[1].bundle_hash)
    assert why is not None and "unreadable" in why


def test_harness_runs_the_check_spends_solves_and_inspect_reports_it(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))
    assert h.invoke(
        "surrogate.check_discretization_3d", {"bundle_dir": "bundle"}, dry_run=True
    ).ok

    env = h.invoke(
        "surrogate.check_discretization_3d",
        {"bundle_dir": "bundle", "holdout_count": 1, "mesh_scales": [0.8, 1.0]},
    )
    assert env.ok, env.error_code
    assert h.fem_solves_used == 2
    result = env.result
    assert result["bundle_hash"] == trained[1].bundle_hash
    assert result["claim_level"] == "NOT_VERIFIED"  # the check never grants a claim
    assert result["discretization_path"].endswith(DISCRETIZATION_NAME)
    assert (ws / "bundle" / DISCRETIZATION_NAME).is_file()
    assert any(p.endswith(DISCRETIZATION_NAME) for p in env.artifact_paths)
    assert env.receipt_sha256 == result["report_hash"]

    info = inspect_parametric_3d_bundle(ws / "bundle")
    assert info["discretization"]["verdict"] == result["verdict"]
    assert info["discretization"]["sha256"]
    assert info["claim_level"] == "NOT_VERIFIED"
    via_harness = h.invoke("surrogate.inspect_bundle", {"bundle_path": "bundle"})
    assert via_harness.result["discretization"]["verdict"] == result["verdict"]


def test_harness_refuses_beyond_the_solve_and_dof_budgets(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    few = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=2))
    env = few.invoke("surrogate.check_discretization_3d", {"bundle_dir": "bundle"})
    assert not env.ok  # 2 designs x 3 meshes = 6 solves
    assert few.fem_solves_used == 0
    assert not (ws / "bundle" / DISCRETIZATION_NAME).exists()

    small = FormaMechAgentHarness(
        ws, budget=HarnessBudget(max_fem_solves=64, max_dofs=300)
    )
    env = small.invoke("surrogate.check_discretization_3d", {"bundle_dir": "bundle"})
    assert not env.ok
    assert small.fem_solves_used == 0
    assert not (ws / "bundle" / DISCRETIZATION_NAME).exists()


def test_fmu_carries_a_matching_check_and_stays_unchanged_without_one(
    trained: tuple[Path, Parametric3DBundle], checked: Any, tmp_path: Path
) -> None:
    bundle = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle)
    plain = export_parametric_3d_to_fmu(bundle, tmp_path / "plain.fmu")
    with zipfile.ZipFile(plain.fmu_path) as zf:
        manifest = json.loads(zf.read("resources/fmu_manifest.json"))
        assert "resources/discretization_check.json" not in zf.namelist()
    assert "discretization_summary" not in manifest

    write_discretization_check(bundle, checked.document())
    withcheck = export_parametric_3d_to_fmu(bundle, tmp_path / "with.fmu")
    with zipfile.ZipFile(withcheck.fmu_path) as zf:
        manifest = json.loads(zf.read("resources/fmu_manifest.json"))
        embedded = json.loads(zf.read("resources/discretization_check.json"))
    assert embedded["bundle_hash"] == trained[1].bundle_hash
    assert manifest["discretization_summary"]["verdict"] == checked.verdict.value
    assert manifest["discretization_check_sha256"]
    assert manifest["claim_level"] == "NOT_VERIFIED"  # unchanged by the check


def test_cli_writes_the_same_sidecar_as_the_harness(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from piginot.cli import main as cli_main

    bundle_dir = tmp_path / "bundle"
    shutil.copytree(trained[0], bundle_dir)
    out = tmp_path / "check.json"
    code = cli_main(
        [
            "cad",
            "parametric-3d",
            "discretization",
            str(bundle_dir),
            "--count",
            "1",
            "--mesh-scales",
            "0.8",
            "1.0",
            "--output",
            str(out),
        ]
    )
    capsys.readouterr()
    assert code in (0, 2)  # 2 = verdict other than MESH_STABLE, as with `qualify`
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["bundle_hash"] == trained[1].bundle_hash
    assert doc["claim_effect"].startswith("none")
    sidecar = json.loads((bundle_dir / DISCRETIZATION_NAME).read_text(encoding="utf-8"))
    assert sidecar["bundle_hash"] == trained[1].bundle_hash
    assert (
        inspect_parametric_3d_bundle(bundle_dir)["discretization"]["verdict"]
        == (doc["verdict"])
    )


# --- the project's reference solver --------------------------------------------------------


def test_harness_records_the_built_in_solver_in_the_ledger(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))
    env = h.invoke(
        "surrogate.check_discretization_3d",
        {"bundle_dir": "bundle", "holdout_count": 1, "mesh_scales": [0.8, 1.0]},
    )
    assert env.ok, env.error_code
    assert env.result["reference_solver"]["id"] == "formamech-fem-3d"
    sidecar = json.loads((ws / "bundle" / DISCRETIZATION_NAME).read_text())
    assert sidecar["reference_solver"]["id"] == "formamech-fem-3d"
    entries = [
        e
        for e in h.read_ledger()
        if e["capability"] == "surrogate.check_discretization_3d"
    ]
    assert [dict(e.get("resolved_arguments", {})) for e in entries] == [
        {"reference_solver": "formamech-fem-3d"}
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="script stand-in for ccx")
def test_the_projects_chosen_solver_produces_the_reference_and_is_named(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv(CALCULIX_ENV_VAR, str(_fake_ccx(tmp_path / "bin" / "ccx")))
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))
    assert h.invoke("validate.select_reference_solver", {"solver": "calculix-ccx"}).ok
    env = h.invoke(
        "surrogate.check_discretization_3d",
        {"bundle_dir": "bundle", "holdout_count": 1, "mesh_scales": [0.8, 1.0]},
    )
    # The stand-in writes one fixed uniaxial field, so what is under test is which
    # solver was asked and how the report says so, not whether the surrogate agrees.
    assert env.ok, env.error_code
    ref = env.result["reference_solver"]
    assert ref["id"] == "calculix-ccx"
    assert ref["independent_of_training_solver"] is True
    assert h.fem_solves_used == 2
    assert env.result["passed"] is False
    for mesh in env.result["designs"][0]["meshes"]:
        assert mesh["fem"]["converged"] is True
    sidecar = json.loads((ws / "bundle" / DISCRETIZATION_NAME).read_text())
    assert sidecar["reference_solver"]["id"] == "calculix-ccx"
    entries = [
        e
        for e in h.read_ledger()
        if e["capability"] == "surrogate.check_discretization_3d"
    ]
    assert [dict(e.get("resolved_arguments", {})) for e in entries] == [
        {"reference_solver": "calculix-ccx"}
    ]


def test_a_missing_solver_is_refused_before_any_solve_or_sidecar(
    trained: tuple[Path, Parametric3DBundle],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    shutil.copytree(trained[0], ws / "bundle")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(CALCULIX_ENV_VAR, raising=False)
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=8))
    env = h.invoke(
        "surrogate.check_discretization_3d",
        {"bundle_dir": "bundle", "reference_solver": "calculix-ccx"},
    )
    assert not env.ok and env.error_code == "BACKEND_UNAVAILABLE"
    assert h.fem_solves_used == 0
    assert not (ws / "bundle" / DISCRETIZATION_NAME).exists()
