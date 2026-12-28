"""The saved loads behind the replay page agree with the study, and can be written."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.fem.loaded_part_3d import LoadedPart3D
from piginot.fem.part_family_3d import PartFamily
from piginot.serving.part_answers_3d import QUANTITIES, PartAnswers3D
from piginot.training.part_model_3d import calibrate_part_model, train_part_model
from scripts.part_answers_replay import REPLAY_SCHEMA, Kept, Tried, write_replay
from tests.rubber_bar_helpers import bar_request

_SAVED = Path(__file__).parents[2] / "docs" / "assets" / "validation"


def test_the_saved_loads_count_what_the_study_counts() -> None:
    replay = json.loads((_SAVED / "part_answers_replay.json").read_text("utf-8"))
    study = json.loads((_SAVED / "part_answers_check.json").read_text("utf-8"))
    rubber = study["rubber"]
    held_out = rubber["held_out"]
    loads = replay["loads"]
    answered = [load for load in loads if not load["doubts"]]
    assert replay["schema"] == REPLAY_SCHEMA
    assert len(loads) == held_out["loads"]
    assert len(answered) == held_out["answered_by_model"]
    assert replay["setup"]["training_solves"] == rubber["training_solves"]
    assert replay["setup"]["calibration_solves"] == rubber["calibration_solves"]
    for name in QUANTITIES:
        said = held_out["quantities"][name]
        band = replay["bands"]["quantities"][name]
        assert abs(band - said["band"]) < 1.0e-6

        def inside(some: list[dict[str, dict[str, float]]], q: str, of: float) -> float:
            gaps = [abs(x["fem"][q] - x["model"][q]) / x["model"][q] for x in some]
            return float(np.mean(np.asarray(gaps) <= of))

        assert inside(loads, name, band) == said["covered"]
        assert inside(answered, name, band) == said["covered_of_those_answered"]
    assert {
        other["kind"]: {k: other[k] for k in ("asked", "answered_by_model")}
        for other in replay["others"]
    } == rubber["other_kinds"]


def test_the_loads_of_a_study_are_written_for_the_page(tmp_path: Path) -> None:
    base = bar_request((0.0, 0.0, -0.04))
    model = train_part_model(base, family=PartFamily(), held_out=1)
    model, bands, report = calibrate_part_model(model, base)
    answers = PartAnswers3D(model, bands, base)

    request = answers.members.loaded("one", size=0.8)
    solved = TorchFemBackend3D().solve(request)
    exact = LoadedPart3D(request).state(np.asarray(solved.nodal_displacement))
    said = answers.answer(request, tolerance=0.5)
    assert said.trusted and said.state is not None
    pushed_back = answers.members.loaded("back", size=-0.5)
    kept = Kept(
        loads=[Tried(request, said, exact, 0.01, 0.2)],
        others={
            "pushed_back": (pushed_back, answers.answer(pushed_back, tolerance=0.5))
        },
    )

    path = tmp_path / "replay.json"
    counts = {"pushed_back": {"asked": 1, "answered_by_model": 0}}
    write_replay(path, model, base, answers, report, kept, counts, 0.5)
    replay = json.loads(path.read_text("utf-8"))

    nodes = len(replay["surface"]["nodes_mm"])
    assert max(max(t) for t in replay["surface"]["triangles"]) == nodes - 1
    (load,) = replay["loads"]
    assert load["size"] == 0.8 and load["turned_deg"] == 0.0
    assert load["force_n"] > 0.0 and not load["doubts"]
    # Two states of the surface: stress as 16 bit, movement as 8 bit.
    picture = load["picture"]
    data = base64.b64decode(picture["data"])
    assert len(data) == picture["states"] * nodes * (2 + 3) == 2 * nodes * 5
    stress = np.frombuffer(data[: 4 * nodes], dtype="<u2").reshape(2, nodes)
    surface = np.unique(np.asarray(base.mesh.surface_triangles))
    np.testing.assert_allclose(
        stress[1] / 65535 * picture["stress_max_mpa"],
        exact.nodal_von_mises_mpa[surface],
        atol=picture["stress_max_mpa"] / 65535 + 1.0e-6,
    )
    assert replay["reversed"]["of"] == 0 and replay["reversed"]["doubts"]
    (other,) = replay["others"]
    assert other["kind"] == "pushed_back" and other["answered_by_model"] == 0
    assert other["picture"]["states"] == 1 and other["places"] is not None
