"""A judge that learns where links with a waist break, from their shape."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.cad.skin_3d import Skin3D
from piginot.geometry.filled_cells_3d import CellGrid, filled_share, skin_of_cells
from piginot.serving.design_judge_3d import (
    JUDGE_FILE,
    BrittleLaw,
    BrokenDesign,
    DesignFamily,
    DesignJudge3D,
    JudgeBand,
    LikelyBreak,
    OtherFamilyError,
    look,
)
from piginot.training.design_judge_3d import (
    DesignLesson,
    JudgeTraining,
    averaged_over_balls,
    teach_operator,
)
from tests.serving.links import FAMILY, link_skin, taught_links, volume

STRENGTH = FAMILY.law.tensile_strength_mpa


def test_the_filled_share_adds_up_to_the_volume() -> None:
    skin = link_skin(3.0, 20.0)
    share, not_closed = filled_share(skin.vertices, skin.triangles, FAMILY.grid)
    assert not_closed == 0.0
    assert share.min() == 0.0
    assert share.max() == 1.0
    assert 8.0 * share.sum() == pytest.approx(volume(3.0, 20.0), rel=1e-3)


def test_a_gap_in_the_skin_shows_and_is_bridged() -> None:
    skin = link_skin()
    up = np.flatnonzero(skin.normals[:, 2] > 0.5)
    torn = Skin3D(skin.vertices, np.delete(skin.triangles, up[:3], axis=0))
    share, not_closed = filled_share(torn.vertices, torn.triangles, FAMILY.grid)
    assert 0.0 < not_closed < 0.05
    assert 8.0 * share.sum() == pytest.approx(volume(4.0, 24.0), rel=0.02)


def test_the_skin_of_the_cells_is_closed_and_as_large_as_the_part() -> None:
    skin = link_skin(3.0, 20.0)
    share, _ = filled_share(skin.vertices, skin.triangles, FAMILY.grid)
    along_x = FAMILY.grid.middles(np.arange(share.size))[:, 0]
    nodes, triangles, x = skin_of_cells(
        share, FAMILY.grid, along_x.reshape(share.shape)
    )
    drawn = Skin3D(nodes, triangles)
    assert drawn.open_edges == 0
    # Outwards, or it would be negative. Its edges are rounded off.
    assert drawn.volume_mm3 == pytest.approx(volume(3.0, 20.0), rel=0.08)
    assert np.abs(np.ptp(nodes, axis=0) - np.ptp(skin.vertices, axis=0)).max() < 1.0
    # The values are those of the cells next to a node.
    assert np.abs(x - nodes[:, 0]).max() < 1.5


def test_a_grid_with_no_cells_is_refused() -> None:
    with pytest.raises(ValueError, match="cells with a size"):
        CellGrid((0.0, 0.0, 0.0), (0, 2, 2), 1.0)


def test_a_part_of_another_family_is_told_why() -> None:
    with pytest.raises(
        OtherFamilyError, match=r"no hole of 8 mm diameter at \(0, 0, 0\)"
    ):
        FAMILY.read(link_skin(hole=3.0))
    skin = link_skin()
    with pytest.raises(OtherFamilyError, match="reaches out of the space"):
        FAMILY.read(Skin3D(skin.vertices + 30.0, skin.triangles))
    with pytest.raises(OtherFamilyError, match="no hole"):
        FAMILY.read(Skin3D(skin.vertices + (1.0, 0.0, 0.0), skin.triangles))


def test_the_stress_is_averaged_by_volume() -> None:
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2], [9, 9, 9.0]]
    )
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])  # of 1/6 and 1/3 mm^3
    values = np.array([0.0, 0.0, 0.0, 4.0, 8.0, 0.0])[:, None]
    middle, far = averaged_over_balls(
        nodes, cells, values, np.array([[0.25, 0.25, 0.0], [0.25, 0.25, 5.0]]), 1.0
    )
    assert middle[0] == pytest.approx((1.0 * 1 + 2.0 * 2) / 3)
    assert far[0] == pytest.approx(1.0)  # nothing in the ball: the nearest one


def test_the_operator_finds_the_waist_of_links_it_has_not_seen() -> None:
    judge, _ = taught_links()
    for waist, at in ((3.2, 18.0), (4.6, 30.0), (3.8, 25.0)):
        found = judge.judge(link_skin(waist, at))
        assert found.trusted, found.doubts
        assert found.load_factor is not None
        # It breaks at its nominal strength.
        right = STRENGTH * 2.0 * waist * 8.0 / 10_000.0
        assert found.load_factor == pytest.approx(right, rel=0.15)
        assert found.low is not None
        assert found.high is not None
        assert found.low < found.load_factor < found.high
        assert abs(found.places[0].at_mm[0] - at) < 5.0
        assert found.places[0].share == 1.0
        assert found.stress_mpa is not None


def test_the_load_follows_the_strength_and_no_other_material() -> None:
    judge, _ = taught_links()
    skin = link_skin(3.5, 22.0)
    own = judge.judge(skin).load_factor
    # Twice as strong, with a process zone of the same length.
    strong = BrittleLaw(110_000.0, 0.26, 4 * 1.9, 500.0)
    assert own is not None
    assert judge.judge(skin, law=strong).load_factor == pytest.approx(2.0 * own)
    tough = judge.judge(skin, law=BrittleLaw(110_000.0, 0.26, 10.0, 250.0))
    assert tough.load_factor is None
    assert "crack forms over 17.6 mm" in tough.doubts[0]
    soft = judge.judge(skin, law=BrittleLaw(110_000.0, 0.45, 1.9, 250.0))
    assert "Poisson" in soft.doubts[0]


def test_a_shape_unlike_the_lessons_is_not_trusted() -> None:
    judge, _ = taught_links()
    # A thin sheet over the middle fills cells that no lesson fills.
    skin = link_skin(4.0, 24.0)
    low = skin.vertices.copy()
    middle = (low[:, 0] > 9.0) & (low[:, 0] < 39.0)
    low[middle, 2] *= 0.2
    odd = judge.judge(Skin3D(low, skin.triangles))
    assert odd.load_factor is not None
    assert not odd.trusted
    assert odd.doubts == ("its shape is unlike those that were learned",)
    lost = judge.judge(link_skin(hole=3.0))
    assert lost.load_factor is None
    assert "no hole" in lost.doubts[0]


def test_a_part_without_a_place_to_break_gets_no_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge, _ = taught_links()
    covered = dataclasses.replace(FAMILY, intact_within_mm=60.0)
    said = dataclasses.replace(judge, family=covered).judge(link_skin())
    assert said.load_factor is None
    assert said.doubts == ("nothing of it lies clear of the holes",)

    def pressed(*args: Any) -> Any:
        values, pictures = look(*args)
        return [-np.abs(v) for v in values], pictures

    monkeypatch.setattr("piginot.serving.design_judge_3d.look", pressed)
    said = judge.judge(link_skin())
    assert said.load_factor is None
    assert "nothing in it is pulled apart by the load" in said.doubts


def test_a_judge_is_kept_and_refused_when_it_was_changed(tmp_path: Path) -> None:
    judge, _ = taught_links()
    assert DesignJudge3D.load(tmp_path) is None
    about = judge.save(tmp_path)
    again = DesignJudge3D.load(tmp_path)
    assert again is not None
    assert again.family == judge.family
    skin = link_skin(3.4, 28.0)
    assert again.judge(skin).load_factor == judge.judge(skin).load_factor
    doc = json.loads(about.read_text(encoding="utf-8"))
    doc["band"]["log_width"] = 0.001
    about.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="does not have the hash"):
        DesignJudge3D.load(tmp_path)
    doc["schema"] = "other"
    (tmp_path / JUDGE_FILE).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="no design judge of this version"):
        DesignJudge3D.load(tmp_path)


def test_the_band_holds_what_the_solver_found() -> None:
    order = np.random.default_rng(3)
    off = order.normal(0.0, 0.05, 40)
    broken = [
        BrokenDesign(f"d{i}", 1.3 * math.exp(v), (0.0, 0.0, 0.0))
        for i, v in enumerate(off)
    ]
    near, far = LikelyBreak((3.0, 0.0, 0.0), 1.0), LikelyBreak((30.0, 0.0, 0.0), 1.0)
    places = [(near, far)] * 30 + [(far, near)] * 5 + [(far,)] * 5
    band = JudgeBand.of(broken, [1.0] * 40, places)
    assert band.stress_factor == pytest.approx(1.3, rel=0.02)
    assert np.mean(np.abs(off - np.median(off)) <= band.log_width) >= 0.9
    assert band.log_width < 0.2
    assert band.median_error == pytest.approx(0.034, abs=0.02)
    assert (band.first_place_right, band.one_place_right) == (0.75, 0.875)


def test_teaching_goes_on_where_it_stopped(tmp_path: Path) -> None:
    _, lessons = taught_links()
    short = JudgeTraining(passes=3, channels=(4, 4, 4))
    whole = teach_operator(FAMILY, lessons[:12], lessons[12:16], short)

    class Stop(Exception):
        pass

    def stop(report: object) -> None:
        raise Stop

    kept = tmp_path / "state.safetensors"
    with pytest.raises(Stop):
        teach_operator(
            FAMILY, lessons[:12], lessons[12:16], short, keep_at=kept, on_pass=stop
        )
    resumed = teach_operator(FAMILY, lessons[:12], lessons[12:16], short, keep_at=kept)
    assert [r.number for r in resumed.passes] == [1, 2, 3]
    one, two = (look(t.network, [lessons[13].design])[0][0] for t in (whole, resumed))
    np.testing.assert_allclose(one, two, atol=1e-6)


def test_lessons_are_kept_and_parts_held_back_are_no_lessons(tmp_path: Path) -> None:
    _, lessons = taught_links()
    again = DesignLesson.load(lessons[0].save(tmp_path))
    assert again.name == lessons[0].name
    np.testing.assert_array_equal(again.design.cells, lessons[0].design.cells)
    np.testing.assert_allclose(again.design.share, lessons[0].design.share)
    np.testing.assert_allclose(again.stress, lessons[0].stress, rtol=1e-3)
    with pytest.raises(ValueError, match="not both"):
        teach_operator(FAMILY, lessons[:3], lessons[2:4])


def test_a_family_is_written_and_read() -> None:
    doc = json.loads(json.dumps(FAMILY.document()))
    assert DesignFamily.from_document(doc) == FAMILY
