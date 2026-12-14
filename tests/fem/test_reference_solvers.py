"""Reference solvers: detection, selection, the adapter, and a genuine CalculiX run."""

from __future__ import annotations

import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.external_solvers import (
    CalculixOracleBackend,
    ExternalSolverConfig,
    OracleUnavailableError,
    _check_calculix_convergence_logs,
    _parse_calculix_sta,
    deck_supports_material_model,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.reference_solvers import (
    CALCULIX_ENV_VAR,
    CALCULIX_SOLVER_ID,
    IN_HOUSE_SOLVER_ID,
    REFERENCE_SOLVER_IDS,
    REFERENCE_SOLVERS,
    ExternalReferenceBackend,
    ReferenceSolverUnavailableError,
    detect_reference_solvers,
    reference_solver_spec,
    resolve_reference_solver,
)

POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="the stand-in solver is an executable script"
)
HAS_CCX = shutil.which("ccx") is not None
needs_ccx = pytest.mark.skipif(not HAS_CCX, reason="CalculiX (ccx) is not installed")

# What a CalculiX run that recovers prints: every iteration that has not converged says
# "no convergence", and a cut-back increment says "divergence; ... decreased" and goes on.
RECOVERING_STDOUT = """
 iteration 1
 no convergence

 iteration 2
 no convergence

 divergence; the increment size is decreased to 5.000000e-01

 iteration 1
 convergence

 Job finished
"""
FAILED_STDOUT = """
 no convergence
 divergence; the increment size is decreased to 7.812500e-03
 *ERROR: too many cutbacks
"""
STA_OK = """SUMMARY OF JOB INFORMATION
  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME
     1          1     1U    9  0.000000E+00  0.000000E+00  0.100000E+01
     1          1     2     3  0.100000E+01  0.100000E+01  0.500000E+00
"""
STA_STUCK = """SUMMARY OF JOB INFORMATION
  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME
     1          1     1U    9  0.000000E+00  0.000000E+00  0.100000E+01
     1          1     2U    9  0.000000E+00  0.000000E+00  0.500000E+00
"""


def _request(
    mesh_kind: str = "tet4", *, model: str = "compressible_neo_hookean"
) -> FemRequest3D:
    maker = make_brick_tet4_mesh if mesh_kind == "tet4" else make_brick_tet10_mesh
    mesh = maker(10.0, 4.0, 4.0, nx=4, ny=2, nz=2)
    material = MaterialSpec(
        name="reference",
        model=model,
        properties={
            "elastic_modulus": Quantity(1000.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.30, Unit.ONE).to_canonical(),
        },
    )
    return FemRequest3D(
        request_id=f"reference-{mesh_kind}",
        mesh=mesh,
        material=material,
        dirichlet_bcs=(
            DirichletBC3D("fix", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (50.0, 0.0, 0.0)),),
        load_steps=4,
    )


def _fake_ccx(path: Path, *, version: str = "9.9") -> Path:
    """An executable stand-in for ``ccx``: answers ``-v`` and writes a uniaxial ``.frd``."""
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "if '-v' in sys.argv:\n"
        f"    print('\\nThis is Version {version}\\n'); sys.exit(0)\n"
        "job = sys.argv[sys.argv.index('-i') + 1]\n"
        "nodes = []\n"
        "in_nodes = False\n"
        "for ln in Path(f'{job}.inp').read_text(encoding='utf-8').splitlines():\n"
        "    if ln.startswith('*NODE,'): in_nodes = True; continue\n"
        "    if ln.startswith('*'): in_nodes = False; continue\n"
        "    if in_nodes and ln.strip():\n"
        "        p = [q.strip() for q in ln.split(',')]\n"
        "        nodes.append((int(p[0]), float(p[1]), float(p[2]), float(p[3])))\n"
        "out = ['    1C', ' -4  DISP        4    1']\n"
        "for nid, x, y, z in nodes:\n"
        "    out.append(f' -1{nid:10d}{0.01 * x:12.5E}{-0.003 * y:12.5E}{-0.003 * z:12.5E}')\n"
        "out += [' -3', ' -4  STRESS      6    1']\n"
        "for nid, x, y, z in nodes:\n"
        "    out.append(f' -1{nid:10d}{10.0:12.5E}{0.0:12.5E}{0.0:12.5E}{0.0:12.5E}{0.0:12.5E}{0.0:12.5E}')\n"
        "out.append(' -3')\n"
        "Path(f'{job}.frd').write_text('\\n'.join(out) + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# --- the catalogue -------------------------------------------------------------------------


def test_the_catalogue_names_five_solvers_with_the_built_in_one_first() -> None:
    assert REFERENCE_SOLVER_IDS[0] == IN_HOUSE_SOLVER_ID
    assert set(REFERENCE_SOLVER_IDS) == {
        "formamech-fem-3d",
        "calculix-ccx",
        "abaqus-cli",
        "dolfinx-subprocess",
        "pyansys-mapdl",
    }
    assert len(set(REFERENCE_SOLVER_IDS)) == len(REFERENCE_SOLVERS)
    with pytest.raises(ValueError, match="choose one of"):
        reference_solver_spec("fluent")


def test_only_the_built_in_solver_is_not_independent_of_what_trained_the_surrogate() -> (
    None
):
    independent = {s.solver_id: s.independent for s in REFERENCE_SOLVERS}
    assert independent[IN_HOUSE_SOLVER_ID] is False
    assert all(v for k, v in independent.items() if k != IN_HOUSE_SOLVER_ID)


# --- detection -----------------------------------------------------------------------------


@POSIX_ONLY
def test_detection_finds_calculix_on_path_and_reports_its_version(
    tmp_path: Path,
) -> None:
    _fake_ccx(tmp_path / "ccx", version="2.99")
    found = {
        d["id"]: d for d in detect_reference_solvers(environ={"PATH": str(tmp_path)})
    }
    ccx = found[CALCULIX_SOLVER_ID]
    assert ccx["status"] == "ready" and ccx["selectable"] is True
    assert ccx["version"] == "2.99"
    assert ccx["executable_path"] == str(tmp_path / "ccx")
    assert ccx["independent_of_training_solver"] is True
    assert ccx["reason"] is None


def test_detection_explains_a_missing_solver_and_what_to_do(tmp_path: Path) -> None:
    found = {
        d["id"]: d for d in detect_reference_solvers(environ={"PATH": str(tmp_path)})
    }
    ccx = found[CALCULIX_SOLVER_ID]
    assert ccx["status"] == "not_installed" and ccx["selectable"] is False
    assert ccx["installed"] is False and ccx["version"] is None
    assert "calculix-ccx" in str(ccx["reason"]) and CALCULIX_ENV_VAR in str(
        ccx["reason"]
    )


@POSIX_ONLY
def test_the_environment_variable_points_at_a_solver_that_is_not_on_path(
    tmp_path: Path,
) -> None:
    (tmp_path / "elsewhere").mkdir()
    exe = _fake_ccx(tmp_path / "elsewhere" / "ccx_dynamic")
    env = {"PATH": str(tmp_path / "empty"), CALCULIX_ENV_VAR: str(exe)}
    ccx = {d["id"]: d for d in detect_reference_solvers(environ=env)}[
        CALCULIX_SOLVER_ID
    ]
    assert ccx["status"] == "ready" and ccx["executable_path"] == str(exe)


def test_a_wrong_environment_variable_is_named_in_the_reason(tmp_path: Path) -> None:
    env = {"PATH": str(tmp_path), CALCULIX_ENV_VAR: str(tmp_path / "no-such-ccx")}
    ccx = {d["id"]: d for d in detect_reference_solvers(environ=env)}[
        CALCULIX_SOLVER_ID
    ]
    assert ccx["status"] == "not_installed"
    assert CALCULIX_ENV_VAR in str(ccx["reason"]) and "not a file" in str(ccx["reason"])


@POSIX_ONLY
def test_abaqus_is_listed_but_not_offered_even_when_it_is_installed(
    tmp_path: Path,
) -> None:
    fake = tmp_path / "abaqus"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    found = {
        d["id"]: d for d in detect_reference_solvers(environ={"PATH": str(tmp_path)})
    }
    abaqus = found["abaqus-cli"]
    assert abaqus["installed"] is True and abaqus["selectable"] is False
    assert abaqus["status"] == "not_supported"
    assert str(fake) in str(abaqus["reason"]) and "licensed Abaqus" in str(
        abaqus["reason"]
    )
    for solver_id in ("dolfinx-subprocess", "pyansys-mapdl"):
        assert found[solver_id]["selectable"] is False
        assert found[solver_id]["reason"]


# --- resolution ----------------------------------------------------------------------------


def test_nothing_chosen_means_the_built_in_solver() -> None:
    for chosen in (None, "", IN_HOUSE_SOLVER_ID):
        resolved = resolve_reference_solver(chosen)
        assert resolved.solver_id == IN_HOUSE_SOLVER_ID
        assert resolved.is_in_house and resolved.backend is None
        assert resolved.document()["independent_of_training_solver"] is False
        assert resolved.document()["warm_start"] is True
        resolved.require_material_model(
            "anything"
        )  # the built-in solver takes any model


def test_an_unknown_solver_is_a_value_error_and_an_unusable_one_says_why(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unknown reference solver"):
        resolve_reference_solver("fluent")
    with pytest.raises(
        ReferenceSolverUnavailableError, match="licensed Abaqus"
    ) as abaqus:
        resolve_reference_solver("abaqus-cli", environ={"PATH": str(tmp_path)})
    assert "licensed Abaqus" in abaqus.value.recovery_hint
    with pytest.raises(ReferenceSolverUnavailableError, match="calculix-ccx"):
        resolve_reference_solver(CALCULIX_SOLVER_ID, environ={"PATH": str(tmp_path)})


@POSIX_ONLY
def test_calculix_resolves_to_a_backend_that_records_who_solved(tmp_path: Path) -> None:
    _fake_ccx(tmp_path / "ccx", version="2.99")
    resolved = resolve_reference_solver(
        CALCULIX_SOLVER_ID, environ={"PATH": str(tmp_path)}
    )
    assert isinstance(resolved.backend, ExternalReferenceBackend)
    assert resolved.backend.backend_name == "calculix-ccx"
    assert resolved.document() == {
        "schema": "formamech.reference-solver-v1",
        "id": "calculix-ccx",
        "label": "CalculiX",
        "kind": "external",
        "version": "2.99",
        "independent_of_training_solver": True,
        "warm_start": False,
    }


@POSIX_ONLY
def test_a_material_the_deck_can_not_express_is_refused_before_any_solve(
    tmp_path: Path,
) -> None:
    _fake_ccx(tmp_path / "ccx")
    resolved = resolve_reference_solver(
        CALCULIX_SOLVER_ID, environ={"PATH": str(tmp_path)}
    )
    resolved.require_material_model("compressible_neo_hookean")
    resolved.require_material_model("Linear_Elastic")
    with pytest.raises(ValueError, match="can not reproduce material model 'pann'"):
        resolved.require_material_model("pann")
    assert deck_supports_material_model("neo_hookean")
    assert not deck_supports_material_model("mooney_rivlin")


# --- the adapter ---------------------------------------------------------------------------


@POSIX_ONLY
def test_the_adapter_ignores_the_warm_start_and_stamps_the_result(
    tmp_path: Path,
) -> None:
    _fake_ccx(tmp_path / "ccx")
    backend = resolve_reference_solver(
        CALCULIX_SOLVER_ID, environ={"PATH": str(tmp_path)}
    ).backend
    assert backend is not None
    request = _request()
    result = backend.solve(
        request,
        initial_displacement=np.zeros((len(request.mesh.nodes), 3)),
        snap_proposer=object(),
        snap_config=object(),
    )
    assert result.converged and result.backend_name == "calculix-ccx"
    assert result.reference_solver is not None
    assert result.reference_solver["id"] == "calculix-ccx"
    assert result.summary_document()["reference_solver"]["warm_start"] is False
    # Work of the dead load on the final displacement, defined as the in-house solver does.
    assert result.external_work_n_mm > 0.0


@POSIX_ONLY
def test_the_adapter_turns_an_unexpressible_problem_into_a_failed_solve(
    tmp_path: Path,
) -> None:
    _fake_ccx(tmp_path / "ccx")
    backend = resolve_reference_solver(
        CALCULIX_SOLVER_ID, environ={"PATH": str(tmp_path)}
    ).backend
    assert backend is not None
    result = backend.solve(_request(model="mooney_rivlin"))
    assert result.converged is False
    assert "can not represent this problem" in result.reason
    assert result.reference_solver is not None


def test_the_adapter_reports_a_solver_that_vanished_after_it_was_chosen(
    tmp_path: Path,
) -> None:
    gone = CalculixOracleBackend(ExternalSolverConfig(executable=str(tmp_path / "ccx")))
    backend = ExternalReferenceBackend(gone, {"id": "calculix-ccx"})
    with pytest.raises(ReferenceSolverUnavailableError, match="calculix-ccx"):
        backend.solve(_request())
    assert isinstance(
        ReferenceSolverUnavailableError("x", "y"), RuntimeError
    ) and not isinstance(
        ReferenceSolverUnavailableError("x", "y"), OracleUnavailableError
    )


# --- reading what CalculiX says ------------------------------------------------------------


def test_a_run_that_recovered_by_cutting_back_is_not_a_failure(tmp_path: Path) -> None:
    """Regression: ``no convergence`` is printed after every Newton iteration that is not
    the last, so reading it as a failure rejected every nonlinear CalculiX run."""
    (tmp_path / "job.sta").write_text(STA_OK, encoding="utf-8")
    assert (
        _check_calculix_convergence_logs(RECOVERING_STDOUT, "", tmp_path, "job") is None
    )


def test_a_run_that_really_failed_is_reported_with_the_solver_s_own_words(
    tmp_path: Path,
) -> None:
    reason = _check_calculix_convergence_logs(FAILED_STDOUT, "", tmp_path, "job")
    assert reason is not None and "too many cutbacks" in reason


def test_a_step_that_never_reached_its_end_is_a_failure_even_without_an_error_line(
    tmp_path: Path,
) -> None:
    (tmp_path / "job.sta").write_text(STA_STUCK, encoding="utf-8")
    reason = _check_calculix_convergence_logs("", "", tmp_path, "job")
    assert reason is not None and "did not reach its end" in reason


def test_the_status_file_gives_the_iteration_count_and_whether_the_step_finished() -> (
    None
):
    ok = _parse_calculix_sta(STA_OK)
    assert (ok.rows, ok.iterations, ok.completed) == (2, 12, True)
    stuck = _parse_calculix_sta(STA_STUCK)
    assert stuck.completed is False and stuck.final_total_time == 0.0
    assert _parse_calculix_sta("").rows == 0


# --- against the genuine program -----------------------------------------------------------


@needs_ccx
@pytest.mark.parametrize("mesh_kind", ["tet4", "tet10"])
def test_real_calculix_agrees_with_the_built_in_solver(mesh_kind: str) -> None:
    """The two programs solve the same neo-Hookean problem; they must land close."""
    request = _request(mesh_kind)
    own = TorchFemBackend3D().solve(request)
    resolved = resolve_reference_solver(CALCULIX_SOLVER_ID)
    assert resolved.backend is not None
    ccx = resolved.backend.solve(request)
    assert own.converged and ccx.converged, ccx.reason
    assert ccx.reference_solver is not None
    assert ccx.reference_solver["version"]
    rel = np.linalg.norm(
        ccx.nodal_displacement - own.nodal_displacement
    ) / np.linalg.norm(own.nodal_displacement)
    # The programs differ in how the volumetric term of the energy is written, so they
    # are not identical; a few percent is the agreement the claim is stated at.
    assert rel < 0.03, rel
    assert ccx.external_work_n_mm == pytest.approx(own.external_work_n_mm, rel=0.04)
    assert ccx.total_newton_iterations >= 2  # read from CalculiX's status file
    assert ccx.min_det_f > 0.0


@needs_ccx
def test_real_calculix_failing_to_converge_is_not_reported_as_a_solution() -> None:
    mesh = make_brick_tet4_mesh(10.0, 4.0, 4.0, nx=4, ny=2, nz=2)
    material = MaterialSpec(
        name="soft",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(10.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.30, Unit.ONE).to_canonical(),
        },
    )
    crushing = FemRequest3D(
        request_id="reference-crush",
        mesh=mesh,
        material=material,
        dirichlet_bcs=(
            DirichletBC3D("fix", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("push", ("x_max",), (-5000.0, 0.0, 0.0)),),
        load_steps=1,
    )
    backend = resolve_reference_solver(CALCULIX_SOLVER_ID).backend
    assert backend is not None
    result = backend.solve(crushing)
    assert result.converged is False
    assert result.reason
