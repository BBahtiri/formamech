"""Ranking candidate parts against one brief: selectors, matching, order, budget, receipt."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from piginot.certify import candidate_ranking as cr
from piginot.certify.candidate_ranking import (
    CandidateInput,
    CandidateMismatch,
    FaceSelectors,
    LoadSelector,
    SelectorError,
    build_candidate_setup,
    rank_candidates,
    ranking_csv,
    ranking_receipt,
    selectors_from_roles,
)
from piginot.certify.part_check import (
    PartCheckReport,
    PartRequirement,
    face_areas_mm2,
    run_part_check,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.mcp_server import ResourceLimitError

SIDES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
BBOX = {s: [s] for s in SIDES}
KINDS = dict.fromkeys(SIDES, "planar")
REQ = PartRequirement(allowable_von_mises_mpa=100.0, safety_factor_target=1.5)


def _roles(*pairs: tuple[str, str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tag, role, load in pairs:
        out.append(
            {
                "face_tag": tag,
                "role": role,
                "force_n": load if isinstance(load, list) else None,
                "pressure_mpa": load if isinstance(load, float) else None,
            }
        )
    return out


CANTILEVER_ROLES = _roles(("x_min", "clamped", None), ("x_max", "loaded", [0, 0, -300]))


def _cantilever_selectors() -> FaceSelectors:
    return selectors_from_roles(CANTILEVER_ROLES, BBOX, KINDS)


def _brick(lz: float = 8.0, ly: float = 10.0, lx: float = 24.0) -> CanonicalMesh3D:
    return make_brick_tet4_mesh(lx=lx, ly=ly, lz=lz, nx=4, ny=2, nz=2)


def _candidate(
    cid: str,
    mesh: CanonicalMesh3D | None = None,
    *,
    bbox: dict[str, list[str]] | None = None,
    kinds: dict[str, str] | None = None,
    volume: float = 1000.0,
) -> CandidateInput:
    return CandidateInput(
        candidate_id=cid,
        label=cid,
        source="family",
        mesh=mesh if mesh is not None else _brick(),
        bbox_classification=bbox if bbox is not None else BBOX,
        face_kinds=kinds if kinds is not None else KINDS,
        volume_mm3=volume,
    )


# ---------------------------------------------------------------------------
# selectors
# ---------------------------------------------------------------------------


def test_selectors_name_the_sides_of_the_brief() -> None:
    sel = _cantilever_selectors()
    assert sel.clamped_sides == ("x_min",)
    assert sel.loads == (LoadSelector(side="x_max", force_n=(0.0, 0.0, -300.0)),)
    assert FaceSelectors.from_document(sel.document()) == sel


def test_a_face_off_the_bounding_box_is_refused_in_plain_words() -> None:
    bbox = {**BBOX, "cylindrical": ["face-0007"]}
    roles = _roles(("x_min", "clamped", None), ("face-0007", "loaded", [0, 0, -1]))
    with pytest.raises(
        SelectorError, match="face-0007 .*cylindrical.*side of the bounding box"
    ):
        selectors_from_roles(roles, bbox, {**KINDS, "face-0007": "cylindrical"})


def test_a_pin_load_is_carried_over_and_not_mixed_with_an_even_one() -> None:
    bbox = {**BBOX, "x_max": ["fa", "fb"]}
    roles = _roles(
        ("x_min", "clamped", None),
        ("fa", "loaded", [0, 0, -100]),
        ("fb", "loaded", [0, 0, -50]),
    )
    both = [roles[0], {**roles[1], "pin": True}, {**roles[2], "pin": True}]
    (load,) = selectors_from_roles(both, bbox, KINDS).loads
    assert load.pin and load.document()["pin"] is True
    with pytest.raises(SelectorError, match="mixes a pin load"):
        selectors_from_roles([*both[:2], roles[2]], bbox, KINDS)


def test_a_side_with_more_faces_than_the_brief_covers_is_refused() -> None:
    bbox = {**BBOX, "x_max": ["x_max", "x_max_b"]}
    with pytest.raises(SelectorError, match="x_max side has 2 face"):
        selectors_from_roles(CANTILEVER_ROLES, bbox, KINDS)


def test_all_faces_of_a_side_are_taken_when_the_brief_covers_them() -> None:
    bbox = {**BBOX, "x_max": ["fa", "fb"]}
    roles = _roles(
        ("x_min", "clamped", None),
        ("fa", "loaded", [0, 0, -100]),
        ("fb", "loaded", [0, 0, -50]),
    )
    sel = selectors_from_roles(roles, bbox, KINDS)
    assert sel.loads == (LoadSelector(side="x_max", force_n=(0.0, 0.0, -150.0)),)


def test_loads_on_one_side_must_agree() -> None:
    bbox = {**BBOX, "x_max": ["fa", "fb"]}
    base = [("x_min", "clamped", None)]
    with pytest.raises(SelectorError, match="different pressures"):
        selectors_from_roles(
            _roles(*base, ("fa", "loaded", 2.0), ("fb", "loaded", 3.0)), bbox, KINDS
        )
    with pytest.raises(SelectorError, match="mixes a force and a pressure"):
        selectors_from_roles(
            _roles(*base, ("fa", "loaded", 2.0), ("fb", "loaded", [0, 0, 1])),
            bbox,
            KINDS,
        )


def test_one_side_cannot_be_clamped_and_loaded() -> None:
    bbox = {**BBOX, "x_min": ["fa", "fb"]}
    roles = _roles(
        ("fa", "clamped", None),
        ("fb", "loaded", [0, 0, -1]),
        ("x_max", "clamped", None),
    )
    with pytest.raises(SelectorError, match="both clamped and loaded"):
        selectors_from_roles(roles, bbox, KINDS)
    with pytest.raises(SelectorError, match="both clamped and loaded"):
        FaceSelectors(
            clamped_sides=("x_min",),
            loads=(LoadSelector(side="x_min", force_n=(0.0, 0.0, 1.0)),),
        )


def test_a_brief_needs_a_support_and_a_load() -> None:
    with pytest.raises(SelectorError, match="clamps no face"):
        FaceSelectors(clamped_sides=(), loads=(LoadSelector("x_max", (0, 0, 1)),))
    with pytest.raises(SelectorError, match="loads no face"):
        FaceSelectors(clamped_sides=("x_min",), loads=())
    with pytest.raises(SelectorError, match="exactly one"):
        LoadSelector(side="x_max")


# ---------------------------------------------------------------------------
# matching a candidate
# ---------------------------------------------------------------------------


def test_a_force_keeps_its_total_whatever_the_loaded_area() -> None:
    sel = _cantilever_selectors()
    for ly, lz in ((10.0, 8.0), (20.0, 12.0)):
        mesh = _brick(ly=ly, lz=lz)
        setup = build_candidate_setup(mesh, BBOX, sel)
        areas = face_areas_mm2(mesh)
        total = sum(
            areas[t] * np.asarray(bc.traction_mpa)
            for bc in setup.traction_bcs
            for t in bc.face_tags
        )
        assert total == pytest.approx([0.0, 0.0, -300.0], abs=1e-9)
        assert setup.clamped_faces == ("x_min",) and setup.loaded_faces == ("x_max",)
        assert [r["role"] for r in setup.roles] == ["clamped", "loaded"]


def test_a_pressure_pushes_into_the_face() -> None:
    sel = FaceSelectors(
        clamped_sides=("x_min",), loads=(LoadSelector(side="x_max", pressure_mpa=2.0),)
    )
    setup = build_candidate_setup(_brick(), BBOX, sel)
    (bc,) = setup.traction_bcs
    assert bc.traction_mpa == pytest.approx((-2.0, 0.0, 0.0), abs=1e-9)


def test_a_candidate_without_a_face_on_the_side_is_unmatched_not_guessed() -> None:
    sel = _cantilever_selectors()
    bbox = {**BBOX, "x_max": []}
    with pytest.raises(CandidateMismatch, match="no face on the x_max side"):
        build_candidate_setup(_brick(), bbox, sel)


def test_a_face_in_both_roles_is_unmatched() -> None:
    sel = _cantilever_selectors()
    bbox = {**BBOX, "x_max": ["x_min"]}
    with pytest.raises(CandidateMismatch, match="both clamped and loaded"):
        build_candidate_setup(_brick(), bbox, sel)


# ---------------------------------------------------------------------------
# ranking with a stand-in for the check
# ---------------------------------------------------------------------------


def _fake_check(table: dict[str, dict[str, Any]]) -> Callable[..., PartCheckReport]:
    """A ``run_part_check`` that answers from ``table`` by candidate id."""

    def fake(mesh: CanonicalMesh3D, **kw: Any) -> PartCheckReport:
        cid = str(kw["provenance"]["candidate_id"])
        spec = table[cid]
        followed = kw["peak_check"] == "auto"
        if followed:
            spec = {**spec, **spec.get("finer", {})}
        kw["charge"](1 + (2 if kw["held_out"] else 0))
        if spec.get("raises"):
            raise ValueError(spec["raises"])
        sf = float(spec["sf"])
        held = float(spec.get("held", sf))
        scenarios = [
            {
                "name": "nominal",
                "safety_factor": sf,
                "stress_for_sf_mpa": 100.0 / sf if sf else None,
            },
            {"name": "overload", "safety_factor": held},
            {"name": "direction_shift", "safety_factor": held + 0.1},
        ]
        doc = {
            "verdict": spec["verdict"],
            "reasons": [f"{cid} reason"],
            "warnings": [],
            "scenarios": scenarios if sf else [],
            "hotspot": {
                "face_tag": "x_min",
                "on_clamped_face": bool(spec.get("support")),
            },
            "part": {
                "volume_mm3": float(spec["mass"]) / 7.85e-3,
                "mass_g": float(spec["mass"]),
                "dof_count": 100,
            },
            "tier1_25": {"passed_tolerance": True},
            "claim": {"verification_tier": "HYPERCIRCLE_CERTIFIED"},
            "peak_stress": {
                "status": "HOLDS"
                if followed and "stopped" not in spec
                else "NOT_CHECKED",
                "stopped": spec.get("stopped"),
            },
            "sharp_corners": spec.get("corners", []),
            "receipt_sha256": f"r-{cid}-{sf}",
        }
        return PartCheckReport(
            verdict=spec["verdict"],
            document=doc,
            nominal_result=None,
            receipt_sha256=doc["receipt_sha256"],
            fem_solves_executed=3 if kw["held_out"] else 1,
        )

    return fake


def _rank(
    ids: list[str],
    table: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    **kw: Any,
) -> cr.RankingReport:
    monkeypatch.setattr(cr, "run_part_check", _fake_check(table))
    # What happens to the leader on finer meshes has its own tests below.
    kw.setdefault("peak_check", "never")
    return rank_candidates(
        [_candidate(i, volume=100.0 * (n + 1)) for n, i in enumerate(ids)],
        selectors=kw.pop("selectors", _cantilever_selectors()),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=7.85,
        requirement=REQ,
        **kw,
    )


TABLE = {
    "heavy-pass": {"verdict": "PASS", "sf": 3.0, "mass": 9.0},
    "light-pass": {"verdict": "PASS", "sf": 1.8, "mass": 4.0},
    "strong-pass": {"verdict": "PASS", "sf": 6.0, "mass": 12.0},
    "near": {"verdict": "NEAR_MISS", "sf": 1.4, "held": 1.2, "mass": 3.0},
    "closer": {"verdict": "NEAR_MISS", "sf": 1.45, "held": 1.4, "mass": 3.0},
    "weak": {"verdict": "FAIL", "sf": 0.5, "mass": 1.0},
    "refused": {"verdict": "REFUSED", "sf": 0.0, "mass": 2.0},
}


def test_pass_before_near_miss_before_fail_then_the_criterion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = [
        "weak",
        "near",
        "heavy-pass",
        "closer",
        "light-pass",
        "refused",
        "strong-pass",
    ]
    light = _rank(ids, TABLE, monkeypatch, rank_by="lightest")
    assert [r.candidate_id for r in light.results] == [
        "light-pass",
        "heavy-pass",
        "strong-pass",
        "closer",
        "near",
        "weak",
        "refused",
    ]
    assert [r.rank for r in light.results] == [1, 2, 3, 4, 5, 6, None]
    strong = _rank(ids, TABLE, monkeypatch, rank_by="safety_factor")
    assert [r.candidate_id for r in strong.results][:3] == [
        "strong-pass",
        "heavy-pass",
        "light-pass",
    ]
    per_volume = _rank(ids, TABLE, monkeypatch, rank_by="sf_per_volume")
    first = per_volume.results[0]
    assert first.verdict == "PASS"
    sf_per_cm3 = [r.sf_per_cm3 for r in per_volume.results[:3]]
    assert sf_per_cm3 == sorted(sf_per_cm3, reverse=True)


def test_a_near_miss_is_ordered_by_its_weakest_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _rank(["near", "closer"], TABLE, monkeypatch)
    # "closer" has the smaller nominal gap and the smaller held-out gap
    assert [r.candidate_id for r in out.results] == ["closer", "near"]


# ---- the leader on finer meshes ---------------------------------------------

UNPROVEN = {"verdict": "UNPROVEN", "sf": 1.7}


def test_the_leader_is_followed_onto_finer_meshes_until_one_keeps_the_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = {
        **TABLE,
        "light-pass": {**TABLE["light-pass"], "finer": UNPROVEN},
        "heavy-pass": {**TABLE["heavy-pass"], "finer": {"sf": 2.8}},
    }
    spent: list[int] = []
    ids = ["weak", "near", "heavy-pass", "light-pass", "strong-pass"]
    out = _rank(ids, table, monkeypatch, peak_check="auto", charge=spent.append)
    rows = {r.candidate_id: r for r in out.results}
    assert [r.candidate_id for r in out.results] == [
        "heavy-pass",
        "strong-pass",
        "near",
        "light-pass",
        "weak",
    ]
    assert rows["light-pass"].verdict == "UNPROVEN"
    assert [r.rank for r in out.results] == [1, 2, 3, 4, 5]
    # The two that led were checked again, and carry what that cost and found.
    assert rows["heavy-pass"].safety_factor == 2.8
    assert rows["heavy-pass"].peak_status == rows["light-pass"].peak_status == "HOLDS"
    assert rows["strong-pass"].peak_status == "NOT_CHECKED"
    assert rows["heavy-pass"].fem_solves == 6
    assert out.document["summary"]["fem_solves"] == sum(spent) == 5 * 3 + 2 * 3
    assert out.document["summary"]["best_peak_status"] == "HOLDS"
    assert out.document["summary"]["peaks_followed"] == 2
    text = " ".join(out.document["warnings"])
    assert "cannot tell whether light-pass carries the load" in text
    assert "was not followed" not in text


def test_a_lower_safety_factor_on_finer_meshes_can_cost_the_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = {
        "a": {"verdict": "PASS", "sf": 3.1, "mass": 5.0, "finer": {"sf": 2.6}},
        "b": {"verdict": "PASS", "sf": 3.0, "mass": 5.0, "finer": {"sf": 2.9}},
    }
    out = _rank(
        ["a", "b"], table, monkeypatch, peak_check="auto", rank_by="safety_factor"
    )
    assert [(r.candidate_id, r.safety_factor) for r in out.results] == [
        ("b", 2.9),
        ("a", 2.6),
    ]


def test_a_leader_whose_peak_cannot_be_followed_keeps_its_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    too_large = {"verdict": "UNPROVEN", "stopped": "a finer mesh has 60066 nodes"}
    table = {
        "light": {"verdict": "PASS", "sf": 2.2, "mass": 1.0, "finer": too_large},
        "heavy": {"verdict": "PASS", "sf": 2.4, "mass": 2.0},
    }
    out = _rank(["light", "heavy"], table, monkeypatch, peak_check="auto")
    assert [(r.candidate_id, r.verdict) for r in out.results] == [
        ("light", "PASS"),
        ("heavy", "PASS"),
    ]
    assert [r.peak_status for r in out.results] == ["NOT_CHECKED"] * 2
    assert [r.fem_solves for r in out.results] == [6, 3]
    (warning,) = (w for w in out.document["warnings"] if "light" in w)
    assert "a finer mesh has 60066 nodes" in warning and "UNPROVEN" in warning

    # A sharp corner is a reason of its own.
    table["light"]["finer"] = {**too_large, "corners": [{"radius_mm": 0.9}]}
    out = _rank(["light", "heavy"], table, monkeypatch, peak_check="auto")
    assert [r.candidate_id for r in out.results] == ["heavy", "light"]


def test_the_ranking_says_when_the_peak_of_the_best_was_not_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = [f"p{i}" for i in range(5)]
    table = {
        i: {"verdict": "PASS", "sf": 2.0, "mass": 1.0 + k, "finer": UNPROVEN}
        for k, i in enumerate(ids)
    }
    many = _rank(ids, table, monkeypatch, peak_check="auto")
    assert many.results[0].candidate_id == f"p{cr.MOST_LEADERS_FOLLOWED}"
    assert any("others were followed before it" in w for w in many.document["warnings"])

    spent = {"n": 0}

    def charge(n: int) -> None:
        if spent["n"] + n > 6:
            raise ResourceLimitError("FEM solve budget exhausted")
        spent["n"] += n

    short = _rank(ids[:2], table, monkeypatch, peak_check="auto", charge=charge)
    assert [r.verdict for r in short.results] == ["PASS", "PASS"]
    assert short.document["summary"]["best_peak_status"] == "NOT_CHECKED"
    assert any("budget exhausted" in w for w in short.document["warnings"])


def test_metrics_are_carried_from_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    kinds = {"a": "planar", "b": "cylindrical", "c": "conical", "d": "bspline"}
    monkeypatch.setattr(cr, "run_part_check", _fake_check(TABLE))
    out = rank_candidates(
        [_candidate("light-pass", kinds=kinds, volume=2000.0)],
        selectors=_cantilever_selectors(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=7.85,
        requirement=REQ,
        peak_check="never",
    )
    (res,) = out.results
    assert res.safety_factor == pytest.approx(1.8)
    assert res.held_out_min_sf == pytest.approx(1.8)
    assert res.n_faces == 4 and res.analytic_face_ratio == pytest.approx(0.75)
    assert res.face_kind_counts == {
        "bspline": 1,
        "conical": 1,
        "cylindrical": 1,
        "planar": 1,
    }
    assert res.sf_per_cm3 == pytest.approx(1.8 / (4.0 / 7.85e-3 / 1000.0))
    assert res.verification_tier == "HYPERCIRCLE_CERTIFIED"
    assert res.mesh_id == _brick().mesh_id
    assert res.receipt_sha256 == "r-light-pass-1.8"
    assert res.fem_solves == 3


def test_summary_reports_the_yield_per_exact_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _rank(["heavy-pass", "light-pass", "weak", "near"], TABLE, monkeypatch)
    s = out.document["summary"]
    assert s["verdict_counts"]["PASS"] == 2 and s["verdict_counts"]["FAIL"] == 1
    assert s["fem_solves"] == 12 == out.fem_solves_executed
    assert s["certified_parts"] == 2
    assert s["certified_parts_per_solve"] == pytest.approx(2 / 12)
    assert s["solves_per_certified_part"] == pytest.approx(6.0)
    assert s["best_candidate_id"] == "light-pass"
    assert s["time_limited"] is False


def test_without_held_out_loads_the_ranking_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _rank(["light-pass"], TABLE, monkeypatch, held_out=False)
    assert out.document["held_out"] is False
    assert out.document["summary"]["fem_solves"] == 1
    assert any("held-out loads were not run" in w for w in out.document["warnings"])


def test_a_peak_on_a_support_is_called_out(monkeypatch: pytest.MonkeyPatch) -> None:
    table = {"a": {"verdict": "PASS", "sf": 2.0, "mass": 1.0, "support": True}}
    out = _rank(["a"], table, monkeypatch)
    assert out.results[0].hotspot_on_support is True
    assert any("upper estimates" in w for w in out.document["warnings"])


def test_unmatched_and_refused_candidates_are_reported_and_not_solved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solved: list[str] = []
    fake = _fake_check(TABLE)

    def spy(mesh: CanonicalMesh3D, **kw: Any) -> PartCheckReport:
        solved.append(kw["provenance"]["candidate_id"])
        return fake(mesh, **kw)

    monkeypatch.setattr(cr, "run_part_check", spy)
    no_x_max = {**BBOX, "x_max": []}
    out = rank_candidates(
        [
            _candidate("light-pass"),
            _candidate("heavy-pass", bbox=no_x_max),
            _candidate("weak"),
        ],
        selectors=_cantilever_selectors(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=7.85,
        requirement=REQ,
        precheck=lambda m: None if m is not None else "never",
    )
    by_id = {r.candidate_id: r for r in out.results}
    assert by_id["heavy-pass"].verdict == "UNMATCHED"
    assert "no face on the x_max side" in by_id["heavy-pass"].reasons[0]
    assert (
        by_id["heavy-pass"].safety_factor is None and by_id["heavy-pass"].rank is None
    )
    assert "heavy-pass" not in solved
    assert out.results[-1].candidate_id == "heavy-pass"

    refused = rank_candidates(
        [_candidate("light-pass")],
        selectors=_cantilever_selectors(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=7.85,
        requirement=REQ,
        precheck=lambda _m: "mesh requires 999 DOFs, exceeding max_dofs=10",
    )
    assert refused.results[0].verdict == "REFUSED"
    assert "999 DOFs" in refused.results[0].reasons[0]
    assert refused.fem_solves_executed == 0


def test_a_check_that_refuses_becomes_a_refused_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = {
        "ok": {"verdict": "PASS", "sf": 2.0, "mass": 1.0},
        "bad": {"raises": "the part has no clamped face"},
    }
    out = _rank(["bad", "ok"], table, monkeypatch)
    assert [r.verdict for r in out.results] == ["PASS", "REFUSED"]
    assert "no clamped face" in out.results[1].reasons[0]


def test_budget_runs_out_midway_and_the_rest_are_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spent = {"n": 0}

    def charge(n: int) -> None:
        if spent["n"] + n > 7:
            raise ResourceLimitError("FEM solve budget exhausted")
        spent["n"] += n

    ids = ["heavy-pass", "light-pass", "weak", "near"]
    out = _rank(ids, TABLE, monkeypatch, charge=charge)
    verdicts = {r.candidate_id: r.verdict for r in out.results}
    assert verdicts == {
        "heavy-pass": "PASS",
        "light-pass": "PASS",
        "weak": "SKIPPED",
        "near": "SKIPPED",
    }
    assert (
        "budget exhausted"
        in {r.candidate_id: r for r in out.results}["weak"].reasons[0]
    )
    assert out.document["summary"]["fem_solves"] == 6 == spent["n"]


def test_a_budget_that_cannot_pay_for_the_first_candidate_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def charge(_n: int) -> None:
        raise ResourceLimitError("FEM solve budget exhausted")

    with pytest.raises(ResourceLimitError):
        _rank(["light-pass"], TABLE, monkeypatch, charge=charge)


def test_the_run_stops_before_the_time_limit_instead_of_being_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 0.0}

    def clock() -> float:
        now["t"] += 10.0
        return now["t"]

    ids = ["heavy-pass", "light-pass", "weak", "near"]
    out = _rank(ids, TABLE, monkeypatch, deadline=60.0, clock=clock)
    verdicts = [r.verdict for r in out.results]
    assert verdicts.count("SKIPPED") >= 1
    assert out.document["summary"]["time_limited"] is True
    assert any("per-call time limit" in w for w in out.document["warnings"])
    assert out.results[0].verdict == "PASS"  # the first one always runs


def test_receipt_is_stable_and_follows_the_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = ["heavy-pass", "light-pass", "weak"]
    a = _rank(ids, TABLE, monkeypatch)
    b = _rank(ids, TABLE, monkeypatch)
    assert a.receipt_sha256 == b.receipt_sha256
    assert ranking_receipt(a.document) == a.receipt_sha256
    # paths written after the receipt do not change it
    with_paths = {**a.document, "ranking_path": "x/ranking.json", "csv_path": "x.csv"}
    assert ranking_receipt(with_paths) == a.receipt_sha256
    changed = dict(TABLE)
    changed["light-pass"] = {**TABLE["light-pass"], "sf": 1.9}
    c = _rank(ids, changed, monkeypatch)
    assert c.receipt_sha256 != a.receipt_sha256
    tampered = {
        **a.document,
        "summary": {**a.document["summary"], "certified_parts": 9},
    }
    assert ranking_receipt(tampered) != a.receipt_sha256


def test_csv_has_one_line_per_candidate_in_rank_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _rank(["weak", "light-pass", "refused"], TABLE, monkeypatch)
    rows = list(csv.DictReader(io.StringIO(ranking_csv(out.results))))
    assert [r["candidate_id"] for r in rows] == ["light-pass", "weak", "refused"]
    assert rows[0]["rank"] == "1" and rows[2]["rank"] == ""
    assert float(rows[0]["safety_factor"]) == pytest.approx(1.8)
    assert rows[0]["receipt_sha256"] == "r-light-pass-1.8"
    assert out.csv_text() == ranking_csv(out.results)


def test_ids_must_be_unique_and_something_must_be_ranked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unique"):
        _rank(["light-pass", "light-pass"], TABLE, monkeypatch)
    with pytest.raises(ValueError, match="no candidates"):
        rank_candidates(
            [],
            selectors=None,
            youngs_modulus_mpa=1.0,
            poisson_ratio=0.3,
            density_g_per_cm3=1.0,
            requirement=REQ,
        )


# ---------------------------------------------------------------------------
# ranking with the real check
# ---------------------------------------------------------------------------


def test_real_checks_rank_a_stiffer_part_above_a_weaker_one() -> None:
    sel = _cantilever_selectors()
    thick, thin = _brick(lz=12.0), _brick(lz=4.0)
    out = rank_candidates(
        [
            _candidate("thin", thin, volume=24.0 * 10.0 * 4.0),
            _candidate("thick", thick, volume=24.0 * 10.0 * 12.0),
        ],
        selectors=sel,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=2.7,
        requirement=PartRequirement(
            allowable_von_mises_mpa=100.0, safety_factor_target=1.5
        ),
        held_out=False,
    )
    by_id = {r.candidate_id: r for r in out.results}
    assert (
        by_id["thick"].safety_factor is not None
        and by_id["thin"].safety_factor is not None
    )
    assert by_id["thick"].safety_factor > by_id["thin"].safety_factor
    # the light part would win on weight, but it does not carry the load
    assert [(r.candidate_id, r.verdict) for r in out.results] == [
        ("thick", "PASS"),
        ("thin", "FAIL"),
    ]
    # The one that leads was followed onto finer meshes, and kept its place.
    assert by_id["thick"].peak_status == "HOLDS"
    assert by_id["thin"].peak_status == "NOT_CHECKED"
    assert by_id["thin"].fem_solves == 1
    assert out.fem_solves_executed == sum(r.fem_solves for r in out.results) >= 5

    # a row is the standalone check of that part under the matched brief, number for number
    setup = build_candidate_setup(thick, BBOX, sel)
    alone = run_part_check(
        thick,
        dirichlet_bcs=setup.dirichlet_bcs,
        traction_bcs=setup.traction_bcs,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        requirement=PartRequirement(
            allowable_von_mises_mpa=100.0, safety_factor_target=1.5
        ),
        density_g_per_cm3=2.7,
        held_out=False,
        sensitivities="never",
    )
    nominal = next(s for s in alone.document["scenarios"] if s["name"] == "nominal")
    assert by_id["thick"].safety_factor == pytest.approx(
        nominal["safety_factor"], rel=1e-12
    )
    assert math.isfinite(by_id["thick"].peak_von_mises_mpa or math.nan)


def test_the_same_load_on_a_wider_part_lowers_the_stress() -> None:
    """The force is kept, so a wider loaded face carries it at lower stress."""
    sel = _cantilever_selectors()
    out = rank_candidates(
        [
            _candidate("narrow", _brick(ly=10.0), volume=1.0),
            _candidate("wide", _brick(ly=30.0), volume=1.0),
        ],
        selectors=sel,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.3,
        density_g_per_cm3=2.7,
        requirement=PartRequirement(
            allowable_von_mises_mpa=150.0, safety_factor_target=1.5
        ),
        held_out=False,
    )
    by_id = {r.candidate_id: r for r in out.results}
    assert (by_id["wide"].peak_von_mises_mpa or 0.0) < (
        by_id["narrow"].peak_von_mises_mpa or 0.0
    )
