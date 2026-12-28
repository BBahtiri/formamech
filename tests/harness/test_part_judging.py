"""Many designs ranked by the load at which they break, and a crack solve that starts there."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.cad.test_skin_3d import write_stl
from tests.serving.links import APART, FAMILY, FORCE, link, link_mesh, taught_links

JUDGE = "surrogate.judge_designs_3d"
ADOPT = "design.adopt_judged_design_3d"
BREAK = "multiphysics.solve_phase_field_fracture_3d"
WAISTS = {"slim": (2.4, 19.0), "stout": (5.3, 27.0), "even": (4.0, 24.0)}
#: Where a waist of 4 mm breaks, by its nominal stress.
EVEN_N = 250.0 * 2.0 * 4.0 * 8.0


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    root = tmp_path_factory.mktemp("judging")
    judge, _ = taught_links()
    judge.save(root / "judges" / "links")
    (root / "designs").mkdir()
    for name, (waist, at) in WAISTS.items():
        write_stl(root / "designs" / f"{name}.stl", link(waist, at))
    write_stl(root / "other.stl", link(hole=3.0))
    h = FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=50))
    Workbench3DWorkspace(root / "part").import_canonical_mesh(
        link_mesh(3.4, 22.0), source="test"
    )
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "part",
            "material": {"preset": "cast-iron-gjl-250"},
            "faces": [
                {"face_tag": "held", "role": "clamped"},
                {"face_tag": "pulled", "role": "loaded", "force_n": [2000.0, 0, 0]},
            ],
        },
    )
    assert env.ok, env.error_message
    return h


@pytest.fixture(scope="module")
def ranked(project: FormaMechAgentHarness) -> dict[str, Any]:
    env = project.invoke(
        JUDGE,
        {
            "workspace_dir": "part",
            "judge_dir": "judges/links",
            "designs": ["designs", "other.stl", "designs/slim.stl"],
            "needed_load_n": EVEN_N,
        },
    )
    assert env.ok, env.error_message
    assert env.result is not None
    assert env.receipt_sha256 == env.result["trust_receipt"]["receipt_sha256"]
    return dict(env.result)


def test_the_strongest_design_comes_first_and_strangers_last(
    ranked: dict[str, Any],
) -> None:
    designs = ranked["designs"]
    assert [d["name"] for d in designs] == ["stout", "even", "slim", "other"]
    assert [d["carries_the_load"] for d in designs] == ["yes", "open", "no", "open"]
    assert ranked["counts"] == {
        "judged": 3,
        "unknown": 1,
        "carry": 1,
        "break": 1,
        "open": 1,
    }
    even, other = designs[1], designs[3]
    assert even["breaks_at_n"]["value"] == pytest.approx(EVEN_N, rel=0.12)
    assert even["breaks_at_n"]["lower"] < EVEN_N < even["breaks_at_n"]["upper"]
    assert abs(even["starts_near_mm"][0][0] - 24.0) < 5.0
    assert other["breaks_at_n"] is None
    assert "no hole of 8 mm diameter" in other["doubts"][0]
    assert "3 of 4 designs judged" in ranked["meaning"]
    assert "stout comes out best" in ranked["meaning"]
    assert ranked["trust_receipt"]["verification_tier"] == "CONFORMAL_BOUNDED"


def test_what_was_ranked_and_the_judge_stay_in_the_project(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    root = project.workspace_root / "part"
    for kind in (ArtifactKind.JUDGED_DESIGNS, ArtifactKind.DESIGN_JUDGE):
        info = KIND_INFO[kind]
        assert info.workspace_file is not None
        path = root / info.workspace_file
        assert path.is_file()
        assert all((path.parent / f).is_file() for f in info.with_files)
    kept = json.loads((root / "results_3d/design_judgements.json").read_text("utf-8"))
    assert kept["designs"] == ranked["designs"]


def test_a_design_can_be_looked_at(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    first, *_, stranger = ranked["designs"]
    assert stranger["view"] is None
    with np.load(project.workspace_root / first["view"]) as view:
        nodes, triangles = view["nodes_mm"], view["triangles"]
        opens = view["nodal_opening_stress_mpa"]
    assert triangles.max() == len(nodes) - 1
    assert opens.shape == (len(nodes),)
    assert opens.min() == 0.0
    # It is as high as anywhere where the crack is expected first.
    away = np.linalg.norm(nodes - np.array(first["starts_near_mm"][0]), axis=1)
    assert opens[away < 4.0].max() > 0.85 * opens.max()
    # The pictures of a ranking make room for those of the next one.
    folder = (project.workspace_root / first["view"]).parent
    before = set(folder.iterdir())
    assert len(before) == 3
    env = project.invoke(JUDGE, {"workspace_dir": "part", "designs": [first["file"]]})
    assert env.ok, env.error_message
    assert set(folder.iterdir()) == {project.workspace_root / first["view"]}
    env = project.invoke(JUDGE, {"workspace_dir": "part", "designs": ["designs"]})
    assert env.ok, env.error_message
    assert set(folder.iterdir()) == before


def test_a_broken_file_does_not_cost_the_other_designs(
    project: FormaMechAgentHarness,
) -> None:
    (project.workspace_root / "torn.stl").write_bytes(b"no triangles here")
    env = project.invoke(
        JUDGE, {"workspace_dir": "part", "designs": ["torn.stl", "designs"]}
    )
    assert env.ok, env.error_message
    assert env.result is not None
    *judged, torn = env.result["designs"]
    assert [d["name"] for d in judged] == ["stout", "even", "slim"]
    assert (torn["name"], torn["breaks_at_n"], torn["view"]) == ("torn", None, None)
    assert "STL" in torn["doubts"][0]
    assert "3 of 4 designs judged" in env.result["meaning"]


def test_the_ranking_can_be_by_volume(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    env = project.invoke(
        JUDGE,
        {"workspace_dir": "part", "designs": ["designs"], "rank_by": "load_per_volume"},
    )
    assert env.ok, env.error_message
    assert env.result is not None
    per = [d["breaks_at_n"]["value"] / d["volume_cm3"] for d in env.result["designs"]]
    assert per == sorted(per, reverse=True)
    assert env.result["needed_load_n"] == FORCE


def test_without_designs_it_judges_the_part_of_the_project(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    env = project.invoke(JUDGE, {"workspace_dir": "part"})
    assert env.ok, env.error_message
    assert env.result is not None
    assert "The part should break at" in env.result["meaning"]
    only = env.result["designs"][0]
    assert only["breaks_at_n"]["value"] == pytest.approx(
        250.0 * 2 * 3.4 * 8.0, rel=0.15
    )


def test_what_cannot_be_judged_says_what_to_do(
    project: FormaMechAgentHarness, tmp_path: Path
) -> None:
    for args, words in (
        ({"workspace_dir": "empty", "designs": ["designs"]}, "no judge of designs"),
        ({"workspace_dir": "part", "judge_dir": "designs"}, "no judge of designs in"),
        ({"workspace_dir": "part", "designs": ["judges"]}, "no STL files in judges"),
        ({"workspace_dir": "part", "designs": ["no.stl"]}, "no design file no.stl"),
        (
            {"workspace_dir": "part", "designs": ["judges/links/judge.json"]},
            "is not an STL file",
        ),
    ):
        env = project.invoke(JUDGE, args)
        assert not env.ok
        assert words in str(env.error_message)


def test_the_crack_solve_starts_where_the_judge_expects_the_crack(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    quick = {
        "workspace_dir": "part",
        "max_nodes": 4000,
        "follow_until_share": 0.95,
    }
    env = project.invoke(BREAK, quick)
    assert env.ok, env.error_message
    assert env.result is not None
    found = env.result["findings"]
    assert found["started_at_places"] is True
    judged = found["judged"]
    assert judged["load_factor"] == pytest.approx(250 * 2 * 3.4 * 8 / 2000, rel=0.15)
    # Its waist is 6.8 mm wide, and it breaks somewhere across it.
    assert judged["started_mm_from_nearest_place"] < 10.0
    assert "The judge of designs expected" in env.result["meaning"]

    alone = project.invoke(BREAK, {**quick, "judged_start": "off"})
    assert alone.ok, alone.error_message
    assert alone.result is not None
    assert "judged" not in alone.result["findings"]
    # On meshes this coarse the crack is smeared over a length that differs.
    assert found["highest_load_factor"] == pytest.approx(
        alone.result["findings"]["highest_load_factor"], rel=0.15
    )


def test_a_judged_design_becomes_a_part_with_its_brief(
    project: FormaMechAgentHarness,
    ranked: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The mesher for skins is an extra that is not installed everywhere.
    monkeypatch.setattr(
        Workbench3DWorkspace,
        "import_step_path",
        lambda ws, path, **kw: ws.import_canonical_mesh(
            link_mesh(*WAISTS[path.stem]), source=path.name
        ),
    )
    again = project.invoke(
        JUDGE,
        {
            "workspace_dir": "part",
            "designs": ["designs", "other.stl"],
            "needed_load_n": EVEN_N,
        },
    )
    assert again.ok, again.error_message
    ask = {"workspace_dir": "part", "design": "stout"}
    env = project.invoke(ADOPT, ask)
    assert env.ok, env.error_message
    assert env.result is not None
    assert env.result["workspace_dir"] == "study_3d_stout"
    roles = {f["face_tag"]: f for f in env.result["brief"]["faces"]}
    assert roles["held"]["role"] == "clamped"
    assert roles["pulled"]["force_n"] == pytest.approx([EVEN_N, 0.0, 0.0])
    assert env.result["brief"]["material"]["name"] == "Grey cast iron GJL-250"
    then = env.result["break_with"]
    assert then["capability"] == BREAK
    assert then["arguments"]["intact_faces"] == ["held", "pulled"]
    assert then["arguments"]["intact_within_mm"] == FAMILY.intact_within_mm
    plan = project.invoke(BREAK, then["arguments"], dry_run=True)
    assert plan.ok, plan.error_message

    for design, words in (
        ("other", "was not judged"),
        ("none", "no design file 'none'"),
    ):
        refused = project.invoke(ADOPT, {**ask, "design": design})
        assert not refused.ok
        assert words in str(refused.error_message)
    write_stl(project.workspace_root / "designs" / "slim.stl", link(2.6, 19.0))
    refused = project.invoke(ADOPT, {**ask, "design": "slim"})
    assert "changed after it was judged" in str(refused.error_message)
    write_stl(project.workspace_root / "designs" / "slim.stl", link(*WAISTS["slim"]))


def test_a_part_that_is_loaded_another_way_is_searched(
    project: FormaMechAgentHarness, ranked: dict[str, Any]
) -> None:
    from piginot.harness.domains.part_judging import expected_break
    from piginot.harness.domains.part_load_histories import open_part
    from piginot.serving.design_judge_3d import BrittleLaw

    faces = [
        {"face_tag": "held", "role": "clamped"},
        {"face_tag": "pulled", "role": "loaded", "force_n": [0, 500.0, 0]},
    ]

    class Ctx:
        """What a call gives the two functions here."""

        def __init__(self, folder: Path) -> None:
            self.folder = folder
            self.max_dofs = 10**6
            self.state_kv: dict[str, Any] = {}

        def resolve_path(self, raw: str) -> Path:
            return self.folder / raw

        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

    ctx: Any = Ctx(project.workspace_root)
    law = FAMILY.law
    env = project.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "sideways",
            "material": {"preset": "cast-iron-gjl-250"},
            "faces": faces,
        },
    )
    assert not env.ok  # there is no part yet
    ws = Workbench3DWorkspace(project.workspace_root / "sideways")
    ws.import_canonical_mesh(link_mesh(), source="test")
    taught_links()[0].save(ws.design_judge_dir)

    def why(changed: list[dict[str, Any]], law: BrittleLaw = law) -> str | None:
        env = project.invoke(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "sideways",
                "material": {"preset": "cast-iron-gjl-250"},
                "faces": changed,
            },
        )
        assert env.ok, env.error_message
        part = open_part(ctx, {"workspace_dir": "sideways"})
        expected, reason = expected_break(ctx, part, law)
        assert (expected is None) == (reason is not None)
        return reason

    assert "another way" in str(why(faces))
    faces[1]["force_n"] = [500.0, 0, 0]
    assert why(faces) is None
    assert "crack forms over" in str(
        why(faces, BrittleLaw(110_000.0, 0.26, 19.0, 250.0))
    )
    faces[0]["face_tag"], faces[1]["face_tag"] = "pulled", "held"
    assert "not held at the same holes" in str(why(faces))


def test_the_mesh_of_a_link_is_the_link() -> None:
    mesh = link_mesh()
    nodes = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]
    volume = np.linalg.det(nodes[:, 1:] - nodes[:, :1]).sum() / 6.0
    skin = FAMILY.read(taught_skin())
    assert volume == pytest.approx(8.0 * skin.share.sum(), rel=0.01)
    assert nodes[..., 0].max() == APART + 8.0


def taught_skin() -> Any:
    from tests.serving.links import link_skin

    return link_skin()
