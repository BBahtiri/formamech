"""UMAT export of a polyconvex neural material (``piginot.export.umat_export``)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from piginot.export.umat_export import (
    UMAT_EXPORT_SCHEMA,
    UMAT_TARGETS,
    _abaqus_tangent_reference,
    _kirchhoff,
    _polar_rotation,
    _random_deformations,
    _random_rotation,
    _to_corotational,
    export_pann_umat,
    render_umat_source,
    verify_umat_parity,
)
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    save_neural_material,
)

needs_fortran = pytest.mark.skipif(
    shutil.which("gfortran") is None and shutil.which("ifx") is None,
    reason="needs a Fortran compiler (gfortran or ifx)",
)

BASES = ("coupled", "isochoric_polyconvex")


def _material(
    basis: str = "coupled",
    dims: tuple[int, ...] = (6, 5),
    seed: int = 3,
    noise: float = 0.1,
) -> PolyconvexNeuralMaterial:
    """A material whose network contributes, not just the Neo-Hookean baseline."""
    mat = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=dims,
            invariant_basis=basis,  # type: ignore[arg-type]
            seed=seed,
            initial_icnn_scale=0.3,
        )
    )
    gen = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in mat.parameters():
            p.add_(noise * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return mat


def test_the_source_is_deterministic_and_names_the_material() -> None:
    mat = _material()
    first = render_umat_source(mat, name="rubber")
    assert first == render_umat_source(mat, name="rubber")
    assert mat.content_hash in first
    assert mat.model_name in first
    assert "subroutine umat(" in first
    assert "Not a run inside Abaqus or CalculiX" in " ".join(
        first.replace("!", " ").split()
    )


@pytest.mark.parametrize("basis", BASES)
def test_the_source_fits_free_form_line_limits(basis: str) -> None:
    source = render_umat_source(_material(basis, dims=(16, 16)))
    assert max(len(line) for line in source.splitlines()) <= 132
    # Weights are DATA statements split per column, never one huge continued array.
    longest_run = run = 0
    for line in source.splitlines():
        run = run + 1 if line.rstrip().endswith("&") else 0
        longest_run = max(longest_run, run)
    assert longest_run < 100


def test_different_weights_give_different_files() -> None:
    assert render_umat_source(_material(seed=1)) != render_umat_source(
        _material(seed=2)
    )


def test_only_a_neural_material_can_be_exported() -> None:
    with pytest.raises(TypeError, match="PolyconvexNeuralMaterial"):
        render_umat_source(object())  # type: ignore[arg-type]


def test_a_name_is_made_safe_for_file_names_and_fortran() -> None:
    source = render_umat_source(_material(), name="my rubber/1")
    assert "! material      : my_rubber_1" in source


@needs_fortran
@pytest.mark.parametrize("basis", BASES)
def test_the_compiled_umat_matches_pytorch_stress_and_tangent(basis: str) -> None:
    mat = _material(basis)
    report = verify_umat_parity(mat, render_umat_source(mat), n_points=12)
    assert report["status"] == "verified", report
    assert report["max_relative_stress_error"] < 1.0e-12
    assert report["max_relative_tangent_error"] < 1.0e-8
    assert report["max_relative_tangent_asymmetry"] < 1.0e-12
    assert report["cutback_at_inadmissible_deformation"] is True


@needs_fortran
def test_a_deeper_network_also_matches() -> None:
    mat = _material("isochoric_polyconvex", dims=(8, 6, 4), noise=0.3)
    report = verify_umat_parity(mat, render_umat_source(mat), n_points=8)
    assert report["status"] == "verified", report


@needs_fortran
def test_the_check_fails_closed_when_the_file_belongs_to_another_material() -> None:
    mat_a = _material(seed=1)
    mat_b = _material(seed=2)
    report = verify_umat_parity(mat_a, render_umat_source(mat_b), n_points=6)
    assert report["status"] == "failed"
    assert report["max_relative_stress_error"] > 1.0e-6


@needs_fortran
def test_the_check_reports_a_compile_failure() -> None:
    mat = _material()
    broken = render_umat_source(mat).replace(
        "end subroutine umat", "end subroutine nope"
    )
    report = verify_umat_parity(mat, broken, n_points=2)
    assert report["status"] == "failed"
    assert "compile" in report["reason"]


def test_without_a_compiler_the_check_says_it_did_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    mat = _material()
    report = verify_umat_parity(mat, render_umat_source(mat))
    assert report["status"] == "not_run"
    assert "Fortran compiler" in report["reason"]


def test_export_writes_source_deck_snippet_and_report(tmp_path: Path) -> None:
    mat = _material()
    report = export_pann_umat(mat, tmp_path / "out", name="rubber", verify=False)
    out = tmp_path / "out"
    assert (out / "umat_rubber.f90").is_file()
    assert "*USER MATERIAL, CONSTANTS=1" in (out / "rubber_material.inp").read_text()
    on_disk = json.loads((out / "rubber_umat_report.json").read_text())
    assert on_disk["schema"] == UMAT_EXPORT_SCHEMA
    assert on_disk["material_content_hash"] == mat.content_hash
    assert on_disk["source_sha256"] == report["source_sha256"]
    assert on_disk["parity"]["status"] == "not_run"


@needs_fortran
def test_export_with_verification_records_the_check(tmp_path: Path) -> None:
    report = export_pann_umat(_material(), tmp_path, n_points=6)
    assert report["parity"]["status"] == "verified"
    assert report["parity"]["compiler"]


@needs_fortran
def test_a_failed_check_raises_after_writing_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.export.umat_export as mod

    monkeypatch.setattr(
        mod,
        "verify_umat_parity",
        lambda *_a, **_k: {"status": "failed", "reason": "forced", "scope": ""},
    )
    with pytest.raises(ValueError, match="failed its material-point check"):
        export_pann_umat(_material(), tmp_path, name="bad")
    assert (
        json.loads((tmp_path / "bad_umat_report.json").read_text())["parity"]["status"]
        == "failed"
    )


def test_the_exported_stress_is_zero_at_the_reference_state_in_pytorch() -> None:
    """The material the file embeds is stress-free at F = I (the file inherits this)."""
    mat = _material("isochoric_polyconvex")
    p0 = mat.first_piola(torch.eye(3, dtype=torch.float64)[None])
    assert float(np.abs(p0.numpy()).max()) < 1.0e-12


def test_a_saved_material_round_trips_into_the_capability(tmp_path: Path) -> None:
    """The artifact that identify.amortized_material writes is what export.umat reads."""
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    ws = tmp_path / "ws"
    (ws / "materials").mkdir(parents=True)
    mat = _material()
    save_neural_material(mat, ws / "materials" / "identified.safetensors")
    harness = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))
    env = harness.invoke(
        "export.umat",
        {
            "material_path": "materials/identified.safetensors",
            "output_dir": "exports/umat",
            "name": "identified",
            "verify": False,
        },
    )
    assert env.ok is True, (env.error_code, env.error_message)
    assert env.result is not None
    assert env.result["files"] == [
        "exports/umat/umat_identified.f90",
        "exports/umat/identified_material.inp",
        "exports/umat/identified_umat_report.json",
    ]
    assert env.receipt_sha256 == env.result["source_sha256"]
    assert set(env.result["files"]) <= set(env.artifact_paths)
    assert harness.fem_solves_used == 0


def test_the_capability_refuses_a_path_outside_the_workspace(tmp_path: Path) -> None:
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    ws = tmp_path / "ws"
    ws.mkdir()
    harness = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))
    env = harness.invoke("export.umat", {"material_path": "../elsewhere.safetensors"})
    assert env.ok is False


# --- the calculix target -------------------------------------------------------------------------
# CalculiX's ABAQUSNL adapter hands a user routine the corotational Cauchy stress R^T sigma R and rotates
# what comes back itself, so a routine that returns the spatial stress is rotated twice (wrong as soon as
# the deformation contains a rotation). The calculix target returns the corotational stress and tangent.


def test_the_targets_are_abaqus_and_calculix_and_abaqus_is_the_default() -> None:
    assert UMAT_TARGETS == ("abaqus", "calculix")
    mat = _material()
    assert render_umat_source(mat) == render_umat_source(mat, target="abaqus")
    assert "fm_pann_polar" not in render_umat_source(mat)


def test_an_unknown_target_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target must be one of"):
        render_umat_source(_material(), target="ansys")
    with pytest.raises(ValueError, match="target must be one of"):
        export_pann_umat(_material(), tmp_path, verify=False, target="ansys")


@pytest.mark.parametrize("basis", BASES)
def test_the_calculix_source_adds_only_the_rotation_to_the_corotational_frame(
    basis: str,
) -> None:
    mat = _material(basis, dims=(16, 16))
    abaqus = render_umat_source(mat)
    calculix = render_umat_source(mat, target="calculix")
    assert calculix != abaqus
    assert "! target        : calculix" in calculix
    assert "R^T sigma R" in calculix
    assert "subroutine fm_pann_polar(f, rr, ok)" in calculix
    assert "call fm_pann_polar(f, rr, polar_ok)" in calculix
    assert max(len(line) for line in calculix.splitlines()) <= 132
    # The weights and the energy are the same; only the frame differs.
    assert mat.content_hash in calculix
    assert calculix.count("data ") == abaqus.count("data ")


def test_the_reference_transform_is_invariant_under_a_rotation_of_the_body() -> None:
    """R^T sigma R and the rotated Jacobian do not change when F becomes Q F (no solver needed)."""
    mat = _material()
    rng = np.random.default_rng(5)
    for f in _random_deformations(6, seed=11):
        q = _random_rotation(rng)
        results = []
        for deformation in (f, q @ f):
            sigma = _kirchhoff(mat, deformation) / float(np.linalg.det(deformation))
            jac = _abaqus_tangent_reference(mat, deformation)
            results.append(_to_corotational(sigma, jac, _polar_rotation(deformation)))
        (s0, c0), (s1, c1) = results
        assert np.abs(s0 - s1).max() < 1.0e-9 * max(1.0, np.abs(s0).max())
        assert np.abs(c0 - c1).max() < 1.0e-5 * max(1.0, np.abs(c0).max())


def test_a_pure_stretch_gives_the_same_stress_in_both_frames() -> None:
    mat = _material()
    f = np.diag([1.3, 0.9, 1.05])
    sigma = _kirchhoff(mat, f) / float(np.linalg.det(f))
    sigma_c, _ = _to_corotational(
        sigma, _abaqus_tangent_reference(mat, f), _polar_rotation(f)
    )
    assert np.allclose(sigma_c, sigma, atol=1.0e-12)


@needs_fortran
@pytest.mark.parametrize("basis", BASES)
def test_the_compiled_calculix_umat_matches_the_rotated_references(basis: str) -> None:
    mat = _material(basis)
    source = render_umat_source(mat, target="calculix")
    report = verify_umat_parity(mat, source, n_points=12, target="calculix")
    assert report["status"] == "verified", report
    assert report["target"] == "calculix"
    assert report["max_relative_stress_error"] < 1.0e-12
    assert report["max_relative_tangent_error"] < 1.0e-8
    assert report["max_relative_objectivity_error"] < 1.0e-12
    assert report["cutback_at_inadmissible_deformation"] is True


@needs_fortran
def test_the_abaqus_file_fails_the_calculix_check() -> None:
    """The file CalculiX rotated twice is exactly the one the calculix check refuses."""
    mat = _material()
    report = verify_umat_parity(
        mat, render_umat_source(mat, target="abaqus"), n_points=12, target="calculix"
    )
    assert report["status"] == "failed"
    assert report["max_relative_stress_error"] > 1.0e-3
    assert report["max_relative_objectivity_error"] > 1.0e-3


@needs_fortran
def test_the_calculix_file_fails_the_abaqus_check() -> None:
    mat = _material()
    report = verify_umat_parity(
        mat, render_umat_source(mat, target="calculix"), n_points=12, target="abaqus"
    )
    assert report["status"] == "failed"


def test_a_calculix_export_has_its_own_file_names_deck_and_report(
    tmp_path: Path,
) -> None:
    mat = _material()
    export_pann_umat(mat, tmp_path, name="rubber", verify=False)
    report = export_pann_umat(
        mat, tmp_path, name="rubber", verify=False, target="calculix"
    )
    assert report["target"] == "calculix"
    assert report["source_file"] == "umat_rubber_calculix.f90"
    assert report["inp_file"] == "rubber_calculix_material.inp"
    deck = (tmp_path / "rubber_calculix_material.inp").read_text()
    assert "*MATERIAL, NAME=ABAQUSNL_RUBBER" in deck
    assert "*ORIENTATION" in deck  # the warning names it
    on_disk = json.loads((tmp_path / "rubber_calculix_umat_report.json").read_text())
    assert on_disk["conventions"]["stress"].startswith("corotational Cauchy stress")
    assert "ABAQUSNL" in on_disk["conventions"]["deck"]
    # The Abaqus export next to it is untouched.
    assert (tmp_path / "umat_rubber.f90").is_file()
    assert (
        json.loads((tmp_path / "rubber_umat_report.json").read_text())["target"]
        == "abaqus"
    )
    assert "*MATERIAL, NAME=RUBBER" in (tmp_path / "rubber_material.inp").read_text()


def test_the_capability_takes_a_target_and_refuses_an_unknown_one(
    tmp_path: Path,
) -> None:
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    ws = tmp_path / "ws"
    (ws / "materials").mkdir(parents=True)
    save_neural_material(_material(), ws / "materials" / "identified.safetensors")
    harness = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))
    args = {
        "material_path": "materials/identified.safetensors",
        "name": "identified",
        "verify": False,
    }
    env = harness.invoke("export.umat", {**args, "target": "calculix"})
    assert env.ok is True, (env.error_code, env.error_message)
    assert env.result is not None
    assert env.result["target"] == "calculix"
    assert env.result["files"][0] == "exports/umat/umat_identified_calculix.f90"
    bad = harness.invoke("export.umat", {**args, "target": "ansys"})
    assert bad.ok is False
