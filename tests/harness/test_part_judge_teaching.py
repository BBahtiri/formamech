"""Teaching a judge for the designs of a part, call by call."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.session import HarnessContext
from piginot.serving.design_judge_3d import BrokenDesign, DesignFamily
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.cad.test_skin_3d import write_stl
from tests.serving.links import link, link_mesh

TEACH = "surrogate.teach_design_judge_3d"
JUDGE = "surrogate.judge_designs_3d"
LESSONS, TO_BREAK = 20, 11
#: How much more load a link takes than its waist does by its nominal stress.
MORE = 1.1


class _Imported:
    def __init__(self, waist: float, at: float) -> None:
        self.mesh = link_mesh(waist, at, layers=2)


@pytest.fixture(scope="module")
def shapes() -> dict[str, tuple[float, float]]:
    order = np.random.default_rng(3)
    return {
        f"link-{i:02d}": (float(order.uniform(2.4, 5.4)), float(order.uniform(17, 31)))
        for i in range(LESSONS + TO_BREAK)
    }


@pytest.fixture
def project(
    tmp_path: Path,
    shapes: dict[str, tuple[float, float]],
    monkeypatch: pytest.MonkeyPatch,
) -> FormaMechAgentHarness:
    """Links as STL files, whose meshes and breaking loads are known without a solve."""
    (tmp_path / "designs").mkdir()
    for name, shape in shapes.items():
        write_stl(tmp_path / "designs" / f"{name}.stl", link(*shape))
    write_stl(tmp_path / "designs" / "stranger.stl", link(hole=3.0))
    write_stl(tmp_path / "new.stl", link(3.6, 21.0))

    def imported(path: Path, **_: Any) -> _Imported:
        return _Imported(*shapes[Path(path).stem])

    def broken(family: DesignFamily, name: str, mesh: Any, **_: Any) -> BrokenDesign:
        nodes = np.asarray(mesh.nodes)
        # Clear of the eyes, the waist is where the side comes in farthest.
        x = np.unique(nodes[(nodes[:, 0] > 8.5) & (nodes[:, 0] < 39.5), 0])
        half = [nodes[nodes[:, 0] == v, 1].max() for v in x]
        k = int(np.argmin(half))
        load = MORE * family.law.tensile_strength_mpa * 2.0 * half[k] * 8.0
        force = float(np.linalg.norm(family.loads[0].force_n))
        return BrokenDesign(name, float(load / force), (float(x[k]), half[k], 4.0))

    monkeypatch.setattr("piginot.cad.importing_3d.import_cad_3d", imported)
    monkeypatch.setattr("piginot.training.design_family_3d.break_design", broken)
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=60))
    Workbench3DWorkspace(tmp_path / "part").import_canonical_mesh(
        link_mesh(4.0, 24.0, layers=2), source="test"
    )
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "part",
            "material": {"preset": "cast-iron-gjl-250"},
            "faces": [
                {"face_tag": "held", "role": "clamped"},
                {"face_tag": "pulled", "role": "loaded", "force_n": [8000.0, 0, 0]},
            ],
        },
    )
    assert env.ok, env.error_message
    return h


ASK = {
    "workspace_dir": "part",
    "designs": ["designs"],
    "broken": TO_BREAK,
    "passes": 25,
    "intact_within_mm": 4.5,
}


def test_a_judge_is_taught_over_several_calls(
    project: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before each reading of the clock there is time for one thing more.
    left = {"looks": 6}

    def stop_at(_: HarnessContext) -> float:
        left["looks"] -= 1
        return time.perf_counter() + (1000.0 if left["looks"] > 0 else -1.0)

    with monkeypatch.context() as short:
        short.setattr(HarnessContext, "stop_at", property(stop_at))
        first = project.invoke(TEACH, ASK)
        assert first.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
        assert "5 of 32 designs are solved" in str(first.recovery_hint)
        assert project.fem_solves_used == 5
        left["looks"] = 32 - 5 + 4
        second = project.invoke(TEACH, ASK)
        assert second.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
        assert "32 of 32 designs are solved" in str(second.recovery_hint)
        assert "4 of 25 passes" in str(second.recovery_hint)

    planned = project.invoke(TEACH, ASK, dry_run=True)
    assert planned.ok, planned.error_message
    assert planned.result is not None
    assert planned.result["details"]["solved_already"] == 32
    assert planned.result["details"]["to_break"] == TO_BREAK

    env = project.invoke(TEACH, ASK)
    assert env.ok, env.error_message
    assert env.result is not None
    # The stranger was refused before it was solved.
    assert project.fem_solves_used == LESSONS + 2 * TO_BREAK
    result = env.result
    assert result["schema"] == "formamech.taught-design-judge-3d-v1"
    assert [x["name"] for x in result["left_out"]] == ["stranger"]
    assert "no hole of 8 mm diameter" in result["left_out"][0]["because"]
    assert result["judge"]["band"]["designs"] == TO_BREAK
    assert result["judge"]["band"]["coverage"] == 0.8
    assert len(result["tested"]) == TO_BREAK
    assert [p["number"] for p in result["passes"]] == list(range(1, 26))
    for row in result["tested"]:
        assert row["judge_n"] == pytest.approx(row["solver_n"], rel=0.4)

    # The project has the judge now, and it knows another link.
    ranked = project.invoke(JUDGE, {"designs": ["new.stl"]})
    assert ranked.ok, ranked.error_message
    assert ranked.result is not None
    assert ranked.result["workspace_dir"] == "part"
    judged = ranked.result["designs"][0]
    assert judged["answered_by"] == "model"
    right = MORE * 250.0 * 2.0 * 3.6 * 8.0
    assert judged["breaks_at_n"]["lower"] < right < judged["breaks_at_n"]["upper"]


def test_what_cannot_be_taught_says_what_is_missing(
    project: FormaMechAgentHarness,
) -> None:
    few = project.invoke(TEACH, {**ASK, "broken": 22})
    assert not few.ok
    assert "32 different designs are too few" in str(few.error_message)
    bare = Workbench3DWorkspace(project.workspace_root / "bare")
    bare.import_canonical_mesh(link_mesh(layers=1), source="test")
    unloaded = project.invoke(
        TEACH, {**ASK, "workspace_dir": "bare", "youngs_modulus_mpa": 110_000.0}
    )
    assert not unloaded.ok
    torn = project.workspace_root / "torn.stl"
    torn.write_bytes(b"no triangles here")
    unread = project.invoke(TEACH, {**ASK, "designs": [*ASK["designs"], "torn.stl"]})
    assert not unread.ok
    assert "torn.stl cannot be used" in str(unread.error_message)
    assert project.fem_solves_used == 0


def test_designs_that_the_solver_cannot_break_do_not_count(
    project: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.training.design_family_3d import NotBrokenError

    def stuck(*_: Any, **__: Any) -> None:
        raise NotBrokenError("3000 nodes were not enough")

    monkeypatch.setattr("piginot.training.design_family_3d.break_design", stuck)
    env = project.invoke(TEACH, {**ASK, "passes": 1})
    assert not env.ok
    assert "only 0 of 11 designs could be broken" in str(env.error_message)
    assert "3000 nodes were not enough" in str(env.error_message)
