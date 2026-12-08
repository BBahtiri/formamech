"""Workbench panels for the break-even gate and contact safety filter."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from piginot.ui.workbench_3d.run2_panels import (  # noqa: E402
    contact_filter_traces,
    reuse_cost_curves,
)
from piginot.verification.amortization import ReuseCosts, RevisionKind  # noqa: E402


def test_reuse_curves_cross_from_fem_to_retrain() -> None:
    costs = ReuseCosts(
        fem_seconds=10.0,
        inference_seconds=0.01,
        lora_adapt_seconds=2.0,
        retrain_seconds=3600.0,
        recalibration_cases=5,
    )
    curves = reuse_cost_curves(
        costs, revision=RevisionKind.PARAMETER_SHIFT, max_queries=1.0e5
    )
    assert curves["winner"][0] == "fem_only"
    assert curves["winner"][-1] == "retrain"
    n = len(curves["queries"])
    assert all(len(v) == n for v in curves["series"].values())


def test_contact_traces_show_filter_prevents_violation() -> None:
    traces = contact_filter_traces(
        "block_wall",
        x0=(0.2, 0.8),
        true_uncertainty=1.1,
        uncertainty_range=(0.8, 1.2),
        steps=60,
    )
    assert traces["unfiltered"]["violated"] is True
    assert traces["filtered"]["violated"] is False


def _app_script() -> str:
    return """
import streamlit as st
from piginot.ui.workbench_3d.run2_panels import render_contact_safety_tab, render_reuse_gate_tab
a, b = st.tabs(["reuse", "contact"])
with a:
    render_reuse_gate_tab(st)
with b:
    render_contact_safety_tab(st)
"""


def test_panels_render_and_react_to_inputs() -> None:
    at = AppTest.from_string(_app_script(), default_timeout=60).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert "Cheapest path" in metrics
    # Few expected queries after a revision: exact FEM must win.
    at.slider(key="reuse_q").set_value(2).run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Cheapest path"] == "fem only"
    # Long horizon: retraining wins.
    at.slider(key="reuse_q").set_value(100000).run()
    assert {m.label: m.value for m in at.metric}["Cheapest path"] == "retrain"
    assert any(
        m.label == "Filtered reaches limit" and m.value == "no" for m in at.metric
    )
