"""The committed result files of the runs on real data, held to their data and limits."""

from __future__ import annotations

import json

import pytest

from scripts.e2e import data
from scripts.e2e.__main__ import RESULTS

# The limits that a run misses, as docs/end-to-end-tests.md reports them. A new miss is a
# regression. A miss that is gone leaves this list and the page.
KNOWN_MISSES: dict[str, set[str]] = {
    "cad_part": {
        "the lighter part meets the brief in a separate solve",
        "a reshaped version that passes is lighter than the part",
        "the safety factor holds on finer meshes in every check",
    },
    "fatigue": {
        "life of a 7075-T651 lug at 12 kN",
        "life of a 7075-T651 lug at 20 kN",
    },
    "robot_arm": {"recorded motions lie inside the stated band"},
}


@pytest.mark.parametrize("flow", sorted(data.FLOWS))
def test_result_file_is_of_the_pinned_data_and_keeps_its_limits(flow: str) -> None:
    doc = json.loads((RESULTS / f"e2e_{flow}_check.json").read_text(encoding="utf-8"))

    pinned = data.lock()
    assert doc["flow"] == flow
    assert doc["real_data"]
    assert doc["files_sha256"] == {f.path: pinned[f.path] for f in data.FLOWS[flow]}
    assert doc["checks"]
    missed = {c["name"] for c in doc["checks"] if not c["passed"]}
    assert missed == KNOWN_MISSES.get(flow, set())


def test_every_data_file_is_pinned_and_has_a_licence() -> None:
    files = [f for flow in data.FLOWS.values() for f in flow]

    assert {f.path for f in files} == set(data.lock())
    assert all(data.SOURCES[f.source].licence for f in files)
