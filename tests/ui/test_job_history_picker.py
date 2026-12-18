"""The recorded-job picker keeps the job the user chose."""

import pytest

pytest.importorskip("streamlit")

SCOPE = "history-test"
WIDGET = f"{SCOPE}-selector"
REMEMBERED = f"{SCOPE}-selected"

APP = f"""
import streamlit as st

from piginot.ui.job_history import _select_job
from piginot.ui.workbench.job_runner import JobRecord


def record(number, state):
    return JobRecord(
        job_id=f"compile-{{number}}",
        kind="compile",
        command=(),
        pid=None,
        state=state,
        exit_code=None,
        started_utc="2026-12-14T00:00:00Z",
        finished_utc=None,
        log_path="",
        output_dir="",
    )


finished = st.session_state.get("finished", False)
jobs = [
    record(2, "SUCCEEDED" if finished else "RUNNING"),
    record(1, "FAILED"),
    record(0, "FAILED"),
]
chosen = _select_job(st, jobs, {SCOPE!r})
st.write(f"detail for {{chosen.job_id if chosen else None}}")
"""


def _picker(at):
    return at.selectbox(key=WIDGET)


def _shown(at) -> str:
    return next(m.value for m in at.markdown if m.value.startswith("detail for "))


def _open_with_old_job_chosen(app_test):
    at = app_test.from_string(APP, default_timeout=30).run()
    assert not at.exception
    assert _shown(at) == "detail for compile-2"
    _picker(at).select("compile-0").run()
    assert not at.exception
    assert _shown(at) == "detail for compile-0"
    assert at.session_state[REMEMBERED] == "compile-0"
    return at


def test_choice_survives_a_job_finishing(workbench_apptest):
    at = _open_with_old_job_chosen(workbench_apptest)
    # Finishing compile-2 renames its label, which rebuilds the picker.
    at.session_state["finished"] = True
    at.run()
    assert not at.exception
    assert _picker(at).value == "compile-0"
    assert _shown(at) == "detail for compile-0"
    assert at.session_state[REMEMBERED] == "compile-0"


def test_rebuilt_picker_opens_on_the_chosen_job_without_a_pushed_value(
    workbench_apptest,
):
    at = _open_with_old_job_chosen(workbench_apptest)
    at.session_state["finished"] = True
    at.run()
    picker = _picker(at).proto
    # The browser mounts the rebuilt picker from its default. A value pushed by
    # the server races the 1 s polling reruns, and a slow browser can drop it,
    # which left the picker blank while the detail still showed compile-0.
    assert picker.options[picker.default].startswith("compile-0 ")
    assert not picker.set_value


def test_rebuilt_picker_reporting_no_choice_does_not_reset_to_newest_job(
    workbench_apptest,
):
    at = _open_with_old_job_chosen(workbench_apptest)
    at.session_state["finished"] = True
    at.run()
    # A freshly rebuilt widget can send an empty value before it adopts the
    # chosen job. The remembered job must not fall back to the newest one.
    _picker(at).set_value(None).run()
    assert not at.exception
    assert at.session_state[REMEMBERED] == "compile-0"
    assert _picker(at).value == "compile-0"
    assert _shown(at) == "detail for compile-0"


def test_user_can_still_move_to_another_job_after_a_finish(workbench_apptest):
    at = _open_with_old_job_chosen(workbench_apptest)
    at.session_state["finished"] = True
    at.run()
    _picker(at).select("compile-1").run()
    assert not at.exception
    assert at.session_state[REMEMBERED] == "compile-1"
    assert _shown(at) == "detail for compile-1"
