"""Hysteresis to part: compounds from twins, the fast complex solver, and the inverse search."""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from piginot.elastomer.compound import (
    bundled_compound,
    bundled_twin,
    compound_from_record,
    compound_from_twin,
    compound_record,
)
from piginot.elastomer.hysteresis_design import (
    DESIGN_RESOLUTION,
    DesignOptions,
    DesignSpace,
    HysteresisTarget,
    _geometry,
    as_meshed_voids,
    design_bushing_for_hysteresis,
    design_material_card,
    targets_from_twin,
)
from piginot.elastomer.twin import CalibratedRange
from piginot.fem.bushing_stiffness_3d import (
    ComplexRateSolver,
    assemble_bushing_operators,
    bulk_from_poisson,
    complex_bushing_stiffness,
    shear_strain_amplitude,
)
from piginot.geometry.bushing import BushingGeometry, make_bushing_mesh

COARSE = (3, 24, 3)


@pytest.fixture(scope="module")
def bush1() -> object:
    return bundled_compound("bush1")


@pytest.fixture(scope="module")
def bush3() -> object:
    return bundled_compound("bush3")


def test_fast_solver_matches_the_direct_factorisation() -> None:
    g = BushingGeometry(
        outer_radius_mm=24.0,
        void_half_angle_deg=30.0,
        void_inner_fraction=0.3,
        void_outer_fraction=0.7,
    )
    mesh = make_bushing_mesh(g, n_radial=3, n_circumferential=24, n_axial=3)
    ops = assemble_bushing_operators(mesh)
    solver = ComplexRateSolver(ops)
    bulk = bulk_from_poisson(1.0, 0.495)
    for shear, case in (
        (1.0 + 0.1j, "radial_x"),
        (1.8 + 0.5j, "radial_y"),
        (0.6 + 0.05j, "axial"),
    ):
        k_fast = solver.rate(shear, bulk, case)
        k_direct = complex_bushing_stiffness(
            mesh,
            frequencies_hz=[10.0],
            shear_moduli_mpa=[shear],
            bulk_modulus_mpa=bulk,
            case=case,
            operators=ops,
        ).stiffness_n_per_mm[0]
        assert abs(k_fast / k_direct - 1.0) < 1e-8
    # The rate is homogeneous of degree one in a common scale of shear and bulk moduli.
    k1 = solver.rate(1.2 + 0.2j, bulk, "radial_x")
    assert abs(solver.rate(2.4 + 0.4j, 2 * bulk, "radial_x") / (2 * k1) - 1.0) < 1e-8
    assert solver.n_direct_fallbacks == 0
    assert solver.n_iterations > 0
    with pytest.raises(ValueError):
        solver.rate(1.0, -1.0)
    # The strain from a solved phasor equals the strain the function solves itself.
    _k, u = solver.solve(1.0 + 0.1j, bulk, "radial_x")
    a = shear_strain_amplitude(
        mesh,
        shear_modulus_mpa=1.0 + 0.1j,
        bulk_modulus_mpa=bulk,
        amplitude=0.1,
        displacement=u,
    )
    b = shear_strain_amplitude(
        mesh,
        shear_modulus_mpa=1.0 + 0.1j,
        bulk_modulus_mpa=bulk,
        amplitude=0.1,
        operators=ops,
    )
    assert a == pytest.approx(b, rel=1e-7)
    assert a[0] > a[1] > 0.0


def test_compound_reproduces_its_twin_on_the_reference_bushing(bush1) -> None:  # type: ignore[no-untyped-def]
    c = bush1
    assert c.inference_residual_stiffness_rel < 1e-3
    assert c.inference_residual_loss_factor_rel < 1e-3
    doc = c.document()
    assert doc["reference_geometry_assumed"] is True
    assert 0.3 < doc["storage_modulus_mpa_at_mid_band"] < 3.0
    s0, s1 = c.strain_band
    assert 0.0 < s0 < s1 < 0.1
    # Outside the calibrated strains the compound uses the twin's physics part and says so.
    assert c.in_range(20.0, 0.0125) and not c.in_range(20.0, 0.5)
    assert abs(c.shear_modulus(20.0, 0.5)) > 0.0
    with pytest.raises(ValueError):
        c.shear_modulus(-1.0, 0.01)
    # The record rebuilds the same compound without FEM.
    again = compound_from_record(json.loads(json.dumps(compound_record(c))))
    assert again.shear_modulus(33.0, 0.012) == pytest.approx(
        c.shear_modulus(33.0, 0.012)
    )
    with pytest.raises(ValueError):
        compound_from_record({"schema": "other"})


def test_compound_cache_is_reused_and_rebuilt_when_stale(tmp_path: Path) -> None:
    twin, src = bundled_twin("bush2")
    kwargs = {
        "name": "bush2",
        "reference_geometry": BushingGeometry(),
        "resolution": COARSE,
        "source": src,
        "cache_dir": tmp_path,
    }
    first = compound_from_twin(twin, **kwargs)  # type: ignore[arg-type]
    assert not first.from_cache and (tmp_path / "bush2.json").is_file()
    second = compound_from_twin(twin, **kwargs)  # type: ignore[arg-type]
    assert second.from_cache
    assert second.correction_log == first.correction_log
    # Another Poisson ratio is another compound: the stale file is rebuilt, never trusted.
    third = compound_from_twin(twin, poisson_ratio=0.49, **kwargs)  # type: ignore[arg-type]
    assert not third.from_cache
    (tmp_path / "bush2.json").write_text("{not json", encoding="utf-8")
    assert not compound_from_twin(twin, **kwargs).from_cache  # type: ignore[arg-type]


def test_as_meshed_voids_follow_the_design_mesh() -> None:
    assert as_meshed_voids(_geometry(15.0, 24.0, 40.0, 0)) is None
    v = as_meshed_voids(_geometry(15.0, 24.0, 40.0, 2))
    assert v is not None
    assert v["inner_radius_mm"] == pytest.approx(18.0)
    assert v["outer_radius_mm"] == pytest.approx(21.0)
    assert v["half_angle_deg"] == pytest.approx(30.0)
    mesh = make_bushing_mesh(
        _geometry(15.0, 24.0, 40.0, 2), n_radial=3, n_circumferential=24, n_axial=2
    )
    pts = np.asarray(mesh.nodes)
    void_nodes = {
        v for i in mesh.semantic_face_tags["void"] for v in mesh.surface_triangles[i]
    }
    r = np.hypot(pts[list(void_nodes), 0], pts[list(void_nodes), 1])
    assert r.min() == pytest.approx(18.0, abs=1e-6)
    assert r.max() == pytest.approx(21.0, abs=0.05)


def test_targets_and_space_are_validated() -> None:
    with pytest.raises(ValueError):
        HysteresisTarget(frequency_hz=0.0, dynamic_stiffness_n_per_mm=1.0)
    with pytest.raises(ValueError):
        HysteresisTarget(frequency_hz=1.0, dynamic_stiffness_n_per_mm=-1.0)
    with pytest.raises(ValueError):
        HysteresisTarget(
            frequency_hz=1.0, dynamic_stiffness_n_per_mm=1.0, loss_factor=3.0
        )
    with pytest.raises(ValueError):
        HysteresisTarget(
            frequency_hz=1.0, dynamic_stiffness_n_per_mm=1.0, case="torsional"
        )
    with pytest.raises(ValueError):
        DesignSpace(outer_radius_mm=(16.0, 17.0), min_wall_mm=3.0)
    with pytest.raises(ValueError):
        DesignSpace(length_mm=(50.0, 40.0))
    with pytest.raises(ValueError):
        DesignSpace(max_void_half_angle_deg=80.0)
    with pytest.raises(ValueError):
        DesignOptions(rank_by="heaviest")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DesignOptions(n_screen=0)
    twin, _ = bundled_twin("bush1")
    with pytest.raises(ValueError, match="outside the twin's calibrated range"):
        targets_from_twin(twin, amplitude_mm=0.1, frequencies_hz=[500.0])
    t = targets_from_twin(
        twin, amplitude_mm=0.1, frequencies_hz=[20.0], with_loss_factor=False
    )
    assert t[0].loss_factor is None


def _known_part_targets(compound, geom, scale, amplitude, freqs, case="radial_x"):  # type: ignore[no-untyped-def]
    """Targets that one exact part has: the inverse search has to find it again."""
    nr, nt, nz = DESIGN_RESOLUTION
    mesh = make_bushing_mesh(geom, n_radial=nr, n_circumferential=nt, n_axial=nz)
    ops = assemble_bushing_operators(mesh)
    strain = amplitude / geom.wall_thickness_mm
    out = []
    for f in freqs:
        k = (
            scale
            * complex_bushing_stiffness(
                mesh,
                frequencies_hz=[f],
                shear_moduli_mpa=[compound.shear_modulus(f, strain)],
                bulk_modulus_mpa=compound.bulk_modulus_mpa,
                case=case,
                operators=ops,
            ).stiffness_n_per_mm[0]
        )
        out.append(
            HysteresisTarget(
                frequency_hz=f,
                dynamic_stiffness_n_per_mm=abs(k),
                loss_factor=k.imag / k.real,
                case=case,
            )
        )
    return out


def test_search_finds_a_known_part_again(bush1, bush3) -> None:  # type: ignore[no-untyped-def]
    known = _geometry(15.0, 22.0, 45.0, 2)
    targets = _known_part_targets(bush3, known, 1.3, 0.1, [5.0, 40.0])
    # Ask for the rate across the voids too: only a part with voids has both.
    targets += _known_part_targets(bush3, known, 1.3, 0.1, [20.0], case="radial_y")
    space = DesignSpace(
        outer_radius_mm=(21.0, 23.0),
        length_mm=(40.0, 50.0),
        max_void_half_angle_deg=45.0,
    )
    calls: list[int] = []
    doc = design_bushing_for_hysteresis(
        targets,
        [bush1, bush3],
        space=space,
        options=DesignOptions(n_screen=8, n_refine=4, n_verify=2, rank_by="closest"),
        charge=calls.append,
    )
    best = doc["best"]
    assert doc["claim"]["found_passing_design"] is True
    assert best["verdict"] == "PASS" and best["compound"] == "bush3"
    assert best["geometry"]["void_half_angle_deg"] > 0.0
    assert best["stiffness_error_max_rel"] < 0.05
    assert doc["solver_check"]["iterative_vs_direct_rel"] < 1e-8
    assert best["screening_agreement_rel"] < 0.02
    assert best["fem_shear_strain_peak"] > best["fem_shear_strain_rms"] > 0.0
    # bush1's rubber damps too little for these targets, and the shortlist says why.
    s1 = next(r for r in doc["shortlist"] if r["compound"] == "bush1")
    assert not s1["kept"] and "rubber has to change" in s1["reason"]
    assert sum(calls) == 2 + 2  # shortlist+screen, refine, two verified
    windows = doc["requirements"]["quantities"]
    assert {q["quantity"] for q in windows} == {
        "dynamic_stiffness_n_per_mm",
        "loss_factor",
    }
    assert len(doc["loops"]) == 3
    assert doc["curves"]["case"] == "radial_x"
    assert "target_dynamic_stiffness_n_per_mm" not in doc["curves"]
    assert all("target_loss_factor" not in e for e in doc["off_design_amplitude"])
    card = design_material_card(
        bush3,
        scale=best["scale"],
        geometry=BushingGeometry.from_mapping(best["geometry"]),
        amplitude_mm=0.1,
        shape_factor_mm=1000.0,
    )
    assert card["compound"] == "bush3" and card["prony_shear_moduli_mpa"]


def test_an_unreachable_target_is_reported_not_faked(bush1) -> None:  # type: ignore[no-untyped-def]
    # Far too stiff for any plausible rubber in this small package.
    targets = [HysteresisTarget(frequency_hz=20.0, dynamic_stiffness_n_per_mm=4.0e6)]
    doc = design_bushing_for_hysteresis(
        targets,
        [bush1],
        space=DesignSpace(outer_radius_mm=(19.0, 21.0), length_mm=(30.0, 40.0)),
        options=DesignOptions(n_screen=3, n_refine=0, n_verify=1),
    )
    best = doc["best"]
    assert best["verdict"] == "FAIL"
    assert doc["claim"]["found_passing_design"] is False
    assert "No verified candidate meets every target" in doc["claim"]["statement"]
    assert any("outside the allowed" in r for r in best["reasons"])
    assert best["scale"] == pytest.approx(best["scale_bounds"][1])


def test_target_outside_every_compound_band_is_refused(bush1) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="calibrated band"):
        design_bushing_for_hysteresis(
            [HysteresisTarget(frequency_hz=400.0, dynamic_stiffness_n_per_mm=2.0e4)],
            [bush1],
            options=DesignOptions(n_screen=1, n_refine=0, n_verify=1),
        )


def test_a_twin_target_carries_curves_and_off_design(bush1) -> None:  # type: ignore[no-untyped-def]
    twin, _ = bundled_twin("bush1")
    targets = targets_from_twin(twin, amplitude_mm=0.1, frequencies_hz=[20.0])
    doc = design_bushing_for_hysteresis(
        targets,
        [bush1],
        space=DesignSpace(outer_radius_mm=(22.0, 24.0), length_mm=(55.0, 65.0)),
        options=DesignOptions(
            n_screen=3, n_refine=0, n_verify=1, rank_by="least_rubber"
        ),
        target_twin=twin,
        target_source={"source": "bundled_twin"},
        deadline=math.inf,
    )
    assert doc["requirements"]["source"]["source"] == "bundled_twin"
    assert len(doc["curves"]["target_loss_factor"]) == len(
        doc["curves"]["frequency_hz"]
    )
    assert all(
        "target_dynamic_stiffness_n_per_mm" in e for e in doc["off_design_amplitude"]
    )
    assert all(doc["curves"]["target_in_range"])


def test_a_target_curve_beyond_its_twins_band_is_flagged(bush1) -> None:  # type: ignore[no-untyped-def]
    twin, _ = bundled_twin("bush1")
    narrow = replace(
        twin,
        calibrated=CalibratedRange(twin.calibrated.amplitude_mm, (10.0, 40.0)),
    )
    doc = design_bushing_for_hysteresis(
        targets_from_twin(narrow, amplitude_mm=0.1, frequencies_hz=[20.0]),
        [bush1],
        space=DesignSpace(outer_radius_mm=(22.0, 24.0), length_mm=(55.0, 65.0)),
        options=DesignOptions(
            n_screen=3, n_refine=0, n_verify=1, rank_by="least_rubber"
        ),
        target_twin=narrow,
        target_source={"source": "project_twin"},
        deadline=math.inf,
    )
    flags = doc["curves"]["target_in_range"]
    assert flags == [
        10.0 * 0.98 <= f <= 40.0 * 1.02 for f in doc["curves"]["frequency_hz"]
    ]
    assert not all(flags) and any(flags)


def test_an_exhausted_time_budget_skips_and_says_so(bush1) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(TimeoutError):
        design_bushing_for_hysteresis(
            [HysteresisTarget(frequency_hz=20.0, dynamic_stiffness_n_per_mm=2.0e4)],
            [bush1],
            options=DesignOptions(n_screen=2, n_refine=0, n_verify=1),
            deadline=0.0,
        )


@pytest.mark.skipif(
    importlib.util.find_spec("gmsh") is None, reason="needs formamech[cad-gpl]"
)
def test_step_body_matches_the_analysed_part(tmp_path: Path) -> None:
    from piginot.cad.bushing_step import write_bushing_step
    from piginot.geometry.bushing import rubber_volume_mm3

    g = _geometry(15.0, 24.0, 40.0, 3)
    info = write_bushing_step(
        tmp_path / "b.step",
        inner_radius_mm=15.0,
        outer_radius_mm=24.0,
        length_mm=40.0,
        voids=as_meshed_voids(g),
    )
    mesh = make_bushing_mesh(g, n_radial=3, n_circumferential=24, n_axial=2)
    # The mesh is a 24-sided polygon around: smaller by the chord factor, no more.
    chord = 24 / (2 * math.pi) * math.sin(2 * math.pi / 24)
    assert rubber_volume_mm3(mesh) / info["volume_mm3"] == pytest.approx(
        chord, rel=1e-6
    )
    assert len(info["sha256"]) == 64
    with pytest.raises(ValueError):
        write_bushing_step(
            tmp_path / "x.step", inner_radius_mm=5.0, outer_radius_mm=4.0, length_mm=1.0
        )
