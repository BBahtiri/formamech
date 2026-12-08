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


def test_material_identification_panel_idle_state_and_backend(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import numpy as np

    from piginot.operators.amortized_constitutive import (
        AmortizedPannOperator,
        save_amortized_operator,
    )
    from piginot.ui.workbench_3d.run2_panels import identify_from_files

    at = AppTest.from_string(
        "import streamlit as st\n"
        "from piginot.ui.workbench_3d.run2_panels import render_material_identification_tab\n"
        "render_material_identification_tab(st)\n",
        default_timeout=60,
    ).run()
    assert not at.exception
    assert any("Upload an observation" in i.value for i in at.info)

    save_amortized_operator(AmortizedPannOperator(), tmp_path / "op.safetensors")
    rng = np.random.default_rng(1)
    np.savez(
        tmp_path / "obs.npz",
        load_factors=np.linspace(0.1, 1.0, 5),
        reactions=rng.standard_normal((5, 2)),
        frame_f2d=np.eye(2) + 0.05 * rng.standard_normal((5, 20, 2, 2)),
    )
    doc = identify_from_files(
        tmp_path / "op.safetensors", (tmp_path / "obs.npz").read_bytes()
    )
    assert doc["claim_level"] == "UNVALIDATED"
    assert doc["checks"]["stress_free_reference_max_abs_mpa"] < 1e-9
