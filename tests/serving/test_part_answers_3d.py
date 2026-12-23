"""Answers from a model with an error band, and the loads that it may not answer."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from piginot.fem.backend_3d import FemRequest3D, TorchFemBackend3D
from piginot.fem.loaded_part_3d import LoadedPart3D
from piginot.fem.part_family_3d import PartFamily
from piginot.serving.part_answers_3d import (
    BANDS_FILE,
    AnswerBands,
    PartAnswers3D,
    quantities_of,
)
from piginot.serving.part_model_3d import PartModel3D
from piginot.training.part_model_3d import calibrate_part_model, train_part_model
from tests.rubber_bar_helpers import bar_mesh, bar_request, rubber

_BASE = bar_request((0.0, 0.0, -0.04))


@pytest.fixture(scope="module")
def measured() -> tuple[PartModel3D, AnswerBands]:
    model = train_part_model(_BASE, family=PartFamily(), held_out=1)
    model, bands, _ = calibrate_part_model(model, _BASE)
    return model, bands


@pytest.fixture(scope="module")
def answers(measured: tuple[PartModel3D, AnswerBands]) -> PartAnswers3D:
    return PartAnswers3D(*measured, _BASE)


def test_an_answer_is_as_close_to_the_solver_as_its_band_says(
    answers: PartAnswers3D,
) -> None:
    request = answers.members.loaded("asked", size=0.8, tilt_deg=(4.0, -3.0))
    said = answers.answer(request, tolerance=0.1)
    assert said.trusted and not said.doubts and said.state is not None
    assert [c.name for c in said.checks] == [
        "same_part",
        "family",
        "possible",
        "balance",
        "tolerance",
    ]
    solved = TorchFemBackend3D().solve(request)
    exact = LoadedPart3D(request).state(np.asarray(solved.nodal_displacement))
    # The same numbers as the solver reports, and the model within its bands of them.
    assert quantities_of(exact)["max_displacement_mm"] == pytest.approx(
        solved.max_displacement_mm
    )
    assert quantities_of(exact)["peak_von_mises_mpa"] == pytest.approx(
        solved.peak_von_mises_mpa
    )
    for name, value in quantities_of(said.state).items():
        band = answers.bands.quantities[name]
        assert 0.0 < band < 0.1
        assert abs(value - quantities_of(exact)[name]) <= band * value
    # The part stays where it is held.
    held = np.asarray(_BASE.mesh.nodes)[:, 0] == 0.0
    assert not np.any(said.state.displacement_mm[held])


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        ({"size": 1.6}, "the size of the loads is outside of what was learned"),
        ({"size": 0.1}, "the size of the loads is outside of what was learned"),
        (
            {"tilt_deg": (0.0, 25.0)},
            "the direction of the loads is outside of what was learned",
        ),
        ({"size": -1.0}, "nothing pushes the part, or it is pushed back"),
    ],
)
def test_a_load_that_was_not_learned_is_not_answered(
    answers: PartAnswers3D, asked: dict[str, object], why: str
) -> None:
    said = answers.answer(
        answers.members.loaded("asked", **asked),  # type: ignore[arg-type]
        tolerance=1.0,
    )
    assert not said.trusted
    assert said.doubts == (why,)


@pytest.mark.parametrize(
    ("other", "why"),
    [
        (bar_request((0.0, 0.0, -0.04), material=rubber(3.1)), "material"),
        (bar_request((0.0, 0.0, -0.04), mesh=bar_mesh(counts=(9, 2, 2))), "mesh"),
        (bar_request((0.0, 0.0, -0.04), loaded="z_max"), "changed"),
        (bar_request((0.0, 0.0, -0.04), held="x_max", loaded="x_min"), "changed"),
        (
            dataclasses.replace(
                _BASE,
                dirichlet_bcs=(
                    dataclasses.replace(
                        _BASE.dirichlet_bcs[0],
                        components=("x", "z"),
                        values_mm=(0.0,) * 2,
                    ),
                ),
            ),
            "held or loaded in another way",
        ),
    ],
)
def test_another_part_gets_no_answer_at_all(
    measured: tuple[PartModel3D, AnswerBands], other: FemRequest3D, why: str
) -> None:
    changed = PartAnswers3D(*measured, other)
    assert changed.changed is not None and why in changed.changed
    said = changed.answer(other, tolerance=1.0)
    assert said.state is None and said.doubts == (changed.changed,)


def test_a_shape_that_does_not_balance_or_a_wide_band_is_not_trusted(
    measured: tuple[PartModel3D, AnswerBands],
) -> None:
    model, bands = measured
    strict = PartAnswers3D(
        model, dataclasses.replace(bands, out_of_balance=1.0e-6), _BASE
    )
    said = strict.answer(_BASE, tolerance=1.0)
    assert not said.trusted and "balancing" in said.doubts[0]
    said = PartAnswers3D(model, bands, _BASE).answer(_BASE, tolerance=1.0e-6)
    assert not said.trusted and "wider than" in said.doubts[0]


def test_a_model_with_a_broken_field_is_caught_by_its_shape(
    measured: tuple[PartModel3D, AnswerBands],
) -> None:
    """The bands say nothing about a prediction that turns the material inside out."""
    model, bands = measured
    nodes = np.asarray(model.regression.mean).copy()
    nodes[::7] += 40.0
    broken = dataclasses.replace(
        model, regression=dataclasses.replace(model.regression, mean=nodes)
    )
    said = PartAnswers3D(
        broken, dataclasses.replace(bands, model_sha256=broken.sha256), _BASE
    ).answer(_BASE, tolerance=1.0)
    assert not said.trusted and said.state is None
    assert "turns material inside out" in said.doubts[0]


def test_bands_belong_to_one_model_and_a_changed_file_is_refused(
    measured: tuple[PartModel3D, AnswerBands], tmp_path: Path
) -> None:
    model, bands = measured
    assert AnswerBands.load(tmp_path) is None
    path = bands.save(tmp_path)
    assert path.name == BANDS_FILE
    assert AnswerBands.load(tmp_path) == bands
    doc = json.loads(path.read_text("utf-8"))
    for change, why in (
        ({"coverage": 0.99}, "hash"),
        ({"schema": "something else"}, "of this version"),
    ):
        path.write_text(json.dumps({**doc, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=why):
            AnswerBands.load(tmp_path)
    with pytest.raises(ValueError, match="another model"):
        PartAnswers3D(model, dataclasses.replace(bands, model_sha256="0"), _BASE)
    with pytest.raises(ValueError, match="share_of_part"):
        AnswerBands.measure(model, _BASE, bands.family, [], share_of_part=0.2)
