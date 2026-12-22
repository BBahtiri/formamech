"""``fem.solve_post_buckling_3d`` on a part of the project, from its brief to an export."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.harness.domains.part_analysis import _what_it_means

FOLDER = "arch"
# 1200 mm2 of loaded face: this force is about 1.6 times what the arch carries.
FORCE_N = -30.0


def _arch() -> CanonicalMesh3D:
    """A shallow clamped arch: 200 mm span, 10 mm rise, 3 mm thick."""
    flat = make_brick_tet10_mesh(200.0, 3.0, 6.0, nx=12, ny=1, nz=1)
    nodes = np.asarray(flat.nodes)
    nodes[:, 1] += 10.0 * np.sin(math.pi * nodes[:, 0] / 200.0)
    return replace(flat, nodes=tuple(map(tuple, nodes.tolist())))


def _harness(root: Path, allowable_mpa: float = 40.0) -> FormaMechAgentHarness:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    h = FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=20))
    Workbench3DWorkspace(h.workspace_root / FOLDER).import_canonical_mesh(
        _arch(), source="arch"
    )
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": FOLDER,
            "faces": [
                {"face_tag": "x_min", "role": "clamped"},
                {"face_tag": "x_max", "role": "clamped"},
                {"face_tag": "y_max", "role": "loaded", "force_n": [0, FORCE_N, 0]},
            ],
            "material": {
                "name": "plastic",
                "youngs_modulus_mpa": 2000.0,
                "poisson_ratio": 0.3,
                "allowable_von_mises_mpa": allowable_mpa,
            },
        },
    )
    assert env.ok, env.error_message
    return h


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    h = _harness(tmp_path_factory.mktemp("arch"))
    env = h.invoke("fem.solve_post_buckling_3d", {"workspace_dir": FOLDER})
    assert env.ok, env.error_message
    assert env.error_code is None
    return h


def _document(h: FormaMechAgentHarness) -> dict[str, object]:
    path = (
        h.workspace_root
        / FOLDER
        / str(KIND_INFO[ArtifactKind.POST_BUCKLING].workspace_file)
    )
    doc: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def test_the_brief_supplies_supports_loads_and_material(
    solved: FormaMechAgentHarness,
) -> None:
    doc = _document(solved)
    assert doc["converged"] is True
    assert doc["design_brief_sha256"] is not None
    assert doc["total_load_n"] == pytest.approx(abs(FORCE_N), rel=0.02)
    limit = doc["limit_load_factor"]
    assert isinstance(limit, float)
    assert limit < 1.0, "the arch snaps before it carries the stated load"
    assert isinstance(doc["linear_buckling_factor"], float)
    assert limit < doc["linear_buckling_factor"]
    assert "gives way at" in str(doc["meaning"])
    assert "does not carry the stated load" in str(doc["meaning"])
    error = doc["energy_balance_error_rel"]
    assert isinstance(error, float) and error < 0.01


def test_both_shapes_are_saved_for_the_viewer(solved: FormaMechAgentHarness) -> None:
    doc = _document(solved)
    travel = {}
    for key in ("limit_fields_npz", "fields_npz"):
        with np.load(solved.workspace_root / str(doc[key])) as data:
            assert data["nodal_von_mises_mpa"].shape == (len(_arch().nodes),)
            travel[key] = float(np.max(np.abs(data["nodal_displacement"])))
    # The arch turns inside out after the limit load.
    assert travel["fields_npz"] > 10.0 > travel["limit_fields_npz"] > 0.5


def test_the_buckled_shape_can_be_exported(solved: FormaMechAgentHarness) -> None:
    doc = _document(solved)
    for name, output in (
        ("export.vtu_or_glb_3d", "limit.vtu"),
        ("export.usd_3d", "limit.usda"),
    ):
        env = solved.invoke(
            name,
            {
                "workspace_dir": FOLDER,
                "fields_npz": doc["limit_fields_npz"],
                "output_path": output,
            },
        )
        assert env.ok, env.error_message
        assert (solved.workspace_root / output).stat().st_size > 1000
    missing = solved.invoke(
        "export.vtu_or_glb_3d",
        {"workspace_dir": FOLDER, "fields_npz": "no.npz", "output_path": "no.vtu"},
    )
    assert not missing.ok


def test_the_same_inputs_give_the_same_receipt(tmp_path: Path) -> None:
    receipts = []
    for run in ("a", "b"):
        h = _harness(tmp_path / run)
        env = h.invoke(
            "fem.solve_post_buckling_3d", {"workspace_dir": FOLDER, "max_steps": 3}
        )
        assert env.ok and env.result is not None, env.error_message
        assert env.result["ended_by"] == "steps"
        assert "Raise max_steps" in env.result["meaning"]
        receipts.append(env.result["receipt_sha256"])
    assert receipts[0] == receipts[1]


def test_a_part_without_supports_and_loads_is_refused(tmp_path: Path) -> None:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    h = FormaMechAgentHarness(tmp_path)
    missing = h.invoke("fem.solve_post_buckling_3d", {"workspace_dir": FOLDER})
    assert not missing.ok
    Workbench3DWorkspace(h.workspace_root / FOLDER).import_canonical_mesh(
        _arch(), source="arch"
    )
    env = h.invoke("fem.solve_post_buckling_3d", {"workspace_dir": FOLDER})
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "boundary" in str(env.error_message) or "support" in str(env.error_message)


def test_stress_above_the_allowable_is_pointed_out(tmp_path: Path) -> None:
    """The path is elastic: a part that breaks first never gets to its limit load."""
    env = _harness(tmp_path, allowable_mpa=5.0).invoke(
        "fem.solve_post_buckling_3d",
        {"workspace_dir": FOLDER, "max_displacement_mm": 5.0},
    )
    assert env.ok and env.result is not None, env.error_message
    assert env.result["ended_by"] == "displacement"
    assert env.result["peak_von_mises_mpa_at_limit"] > 5.0
    assert "may fail before it buckles" in env.result["meaning"]


@pytest.mark.parametrize(
    ("ended_by", "says"),
    [
        ("load", "goes on carrying"),
        ("displacement", "moved by 25 mm"),
        ("steps", "Raise max_steps"),
        ("stalled", "could not follow it further"),
    ],
)
def test_a_part_that_carries_its_load_is_told_how_far_that_is_known(
    ended_by: str, says: str
) -> None:
    document = {
        "limit_load_factor": None,
        "max_load_factor_reached": 1.5,
        "linear_buckling_factor": 1.4,
        "ended_by": ended_by,
        "path": {"max_displacement_mm": [0.0, 25.0]},
    }
    text = _what_it_means(document)
    assert text.startswith("The part carried 1.5 times the stated load without giving")
    assert says in text
