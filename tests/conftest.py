from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests import read_guard


@pytest.fixture(scope="session", autouse=True)
def _capability_calls_are_watched() -> None:
    try:
        read_guard.install()
    except ImportError:
        pass  # An installation without the harness has no calls to watch.


@pytest.fixture(autouse=True)
def every_project_file_a_capability_reads_is_recorded(
    _capability_calls_are_watched: None,
) -> Iterator[None]:
    """See ``tests/read_guard.py``."""
    yield
    unrecorded = read_guard.take_unrecorded()
    assert not unrecorded, (
        "a capability read project files its ledger entry does not name, so its trail in the "
        "provenance graph would be incomplete. Declare them in piginot/harness/artifacts.py, "
        "or call ctx.record_input when only another file names them:\n  "
        + "\n  ".join(unrecorded)
    )
