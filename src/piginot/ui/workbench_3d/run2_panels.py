"""Workbench panels for the reuse gate, the contact safety filter and one-pass material identification.

Both panels call the same library code the MCP / CLI capabilities use
(``governance.decide_reuse``, ``control.filter_rollout_cbf`` and ``identify.amortized_material``), so what a user
sees in the browser is exactly what an agent receives.
"""

from __future__ import annotations

import importlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from piginot.robotics.rollout_cbf_scenarios import (
    SCENARIOS,
    build_scenario_filter,
    simulate_closed_loop,
)
from piginot.verification.amortization import (
    ReuseCosts,
    ReuseDecision,
    RevisionKind,
    reuse_decision,
)

_OPTIONS = ("fem_only", "test_time_lora", "retrain", "serve")


def reuse_cost_curves(
    costs: ReuseCosts,
    *,
    revision: RevisionKind,
    max_queries: float,
    points: int = 80,
) -> dict[str, Any]:
    """Total seconds per option over a query range, plus the winner per point."""
    qs = np.unique(np.round(np.geomspace(1.0, max(max_queries, 2.0), points)))
    series: dict[str, list[float]] = {}
    winners: list[str] = []
    for q in qs:
        d = reuse_decision(costs, revision=revision, expected_queries=float(q))
        winners.append(d.option.value)
        for name, total in d.option_seconds.items():
            series.setdefault(name, []).append(total)
    return {"queries": [float(q) for q in qs], "series": series, "winner": winners}


def render_reuse_gate_tab(st: Any) -> ReuseDecision:
    """Interactive 'should I adapt, retrain, or just run FEM?' panel."""
    go: Any = importlib.import_module("plotly.graph_objects")
    st.subheader("Revision reuse gate")
    st.caption(
        "After a parameter, boundary-operator or geometry change, decide whether "
        "adapting or retraining the surrogate beats exact FEM for the queries you "
        "still expect. Ties go to exact FEM (fail-closed)."
    )
    left, right = st.columns([1.0, 1.6], gap="large")
    with left:
        fem_s = st.slider("Exact FEM solve (s)", 0.5, 300.0, 12.0, 0.5, key="reuse_fem")
        inf_ms = st.slider(
            "Surrogate inference (ms)", 0.5, 500.0, 15.0, 0.5, key="reuse_inf"
        )
        lora_s = st.slider(
            "Test-time LoRA adapt (s)", 0.0, 120.0, 6.0, 0.5, key="reuse_lora"
        )
        retrain_s = st.slider(
            "Retrain (s)", 10.0, 36000.0, 1800.0, 10.0, key="reuse_retrain"
        )
        recal = st.slider("Recalibration FEM solves", 0, 100, 12, 1, key="reuse_recal")
        rollback = st.slider(
            "LoRA rollback probability", 0.0, 1.0, 0.1, 0.05, key="reuse_rb"
        )
        revision = RevisionKind(
            st.selectbox(
                "What changed?",
                [k.value for k in RevisionKind],
                index=1,
                key="reuse_rev",
            )
        )
        expected = st.slider(
            "Expected remaining queries", 1, 100000, 500, 1, key="reuse_q"
        )
    costs = ReuseCosts(
        fem_seconds=fem_s,
        inference_seconds=inf_ms / 1000.0,
        lora_adapt_seconds=lora_s,
        retrain_seconds=retrain_s,
        recalibration_cases=recal,
        lora_rollback_probability=rollback,
    )
    decision = reuse_decision(
        costs, revision=revision, expected_queries=float(expected)
    )
    with right:
        st.metric("Cheapest path", decision.option.value.replace("_", " "))
        st.caption(decision.reason)
        curves = reuse_cost_curves(costs, revision=revision, max_queries=100000.0)
        fig = go.Figure()
        for name in _OPTIONS:
            if name in curves["series"]:
                fig.add_trace(
                    go.Scatter(
                        x=curves["queries"],
                        y=curves["series"][name],
                        mode="lines",
                        name=name,
                    )
                )
        fig.add_vline(x=expected, line_dash="dash")
        fig.update_xaxes(type="log", title="Expected queries")
        fig.update_yaxes(type="log", title="Total seconds")
        fig.update_layout(height=360, margin={"t": 20, "b": 40, "l": 50, "r": 20})
        st.plotly_chart(fig, width="stretch")
        st.json(decision.document(), expanded=False)
        st.download_button(
            "Copy as `reuse_gate` for any training capability (JSON)",
            data=__import__("json").dumps(
                {
                    "costs": costs.document(),
                    "expected_queries": expected,
                    "revision": revision.value,
                },
                indent=2,
            ),
            file_name="reuse_gate.json",
            mime="application/json",
        )
    return decision


def contact_filter_traces(
    scenario: str,
    *,
    x0: Sequence[float],
    true_uncertainty: float,
    uncertainty_range: tuple[float, float],
    steps: int,
) -> dict[str, dict[str, Any]]:
    """Filtered and unfiltered closed loops for the same plant, for plotting."""
    common: dict[str, Any] = {
        "x0": (float(x0[0]), float(x0[1])),
        "true_uncertainty": true_uncertainty,
        "steps": steps,
        "uncertainty_range": uncertainty_range,
    }
    return {
        "filtered": simulate_closed_loop(scenario, filtered=True, **common),
        "unfiltered": simulate_closed_loop(scenario, filtered=False, **common),
    }


def render_contact_safety_tab(st: Any) -> None:
    """Interactive contact-safety panel: filtered vs unfiltered closed loop."""
    go: Any = importlib.import_module("plotly.graph_objects")
    st.subheader("Contact safety filter (derivative-free)")
    st.caption(
        "Pushes a block toward a rigid wall with unknown mass or friction. The filter "
        "rolls candidate controls forward under a backup policy and N disturbance "
        "samples, then verifies the control it emits."
    )
    left, right = st.columns([1.0, 1.6], gap="large")
    with left:
        scenario = st.selectbox("Scenario", list(SCENARIOS), key="rcbf_scn")
        label = SCENARIOS[scenario].uncertainty_label
        lo, hi = st.slider(
            f"Assumed {label} range", 0.3, 2.0, (0.8, 1.2), 0.05, key="rcbf_range"
        )
        true_u = st.slider(
            f"True {label} (unknown to the filter)",
            0.3,
            2.0,
            1.1,
            0.05,
            key="rcbf_true",
        )
        p0 = st.slider("Start position", 0.0, 0.8, 0.2, 0.05, key="rcbf_p0")
        v0 = st.slider("Start velocity", 0.0, 2.5, 0.8, 0.1, key="rcbf_v0")
        steps = st.slider("Steps", 20, 120, 60, 5, key="rcbf_steps")
    traces = contact_filter_traces(
        scenario,
        x0=(p0, v0),
        true_uncertainty=true_u,
        uncertainty_range=(lo, hi),
        steps=steps,
    )
    with right:
        t = [i * traces["filtered"]["dt_s"] for i in range(steps)]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=t, y=traces["unfiltered"]["position"], name="unfiltered")
        )
        fig.add_trace(
            go.Scatter(x=t, y=traces["filtered"]["position"], name="filtered")
        )
        fig.add_hline(
            y=traces["filtered"]["limit"], line_dash="dash", annotation_text="limit"
        )
        fig.update_layout(
            height=340,
            xaxis_title="time (s)",
            yaxis_title="position",
            margin={"t": 20, "b": 40, "l": 50, "r": 20},
        )
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        c1.metric(
            "Unfiltered reaches limit",
            "yes" if traces["unfiltered"]["violated"] else "no",
        )
        c2.metric(
            "Filtered reaches limit", "yes" if traces["filtered"]["violated"] else "no"
        )
        filt = build_scenario_filter(scenario, uncertainty_range=(lo, hi))
        res = filt.filter_action(np.array([p0, v0]), np.array([3.0]))
        st.caption(
            f"First decision: `{res.state.value}`, {res.filter_time_ms:.2f} ms. {res.reason}"
        )


__all__ = (
    "contact_filter_traces",
    "render_contact_safety_tab",
    "render_reuse_gate_tab",
    "reuse_cost_curves",
)


def identify_from_files(
    operator_path: str | Path, observation: str | Path | bytes
) -> dict[str, Any]:
    """Same call chain as the ``identify.amortized_material`` capability, minus the sandbox."""
    from piginot.operators.amortized_constitutive import (
        identify_material,
        load_amortized_operator,
        observation_from_npz,
    )

    op = load_amortized_operator(operator_path)
    src: Any = (
        io.BytesIO(observation) if isinstance(observation, bytes) else observation
    )
    doc = identify_material(op, observation_from_npz(src))
    doc.pop("material")
    return doc


def render_material_identification_tab(st: Any) -> dict[str, Any] | None:
    """Identify a polyconvex material from DIC frames with a trained operator."""
    go: Any = importlib.import_module("plotly.graph_objects")
    st.subheader("Material identification from DIC (one forward pass)")
    st.caption(
        "A trained operator maps full-field displacement frames and reaction forces to a "
        "polyconvex hyperelastic law without an inverse-FEM loop. The result is admissible "
        "by construction and stays UNVALIDATED until it passes blind physical holdouts."
    )
    left, right = st.columns([1.0, 1.6], gap="large")
    with left:
        op_path = st.text_input(
            "Operator checkpoint",
            ".formamech-runs/run2/operator.safetensors",
            key="amat_op",
        )
        up = st.file_uploader(
            "Observation (.npz: load_factors, reactions, frame_f2d)",
            type=["npz"],
            key="amat_obs",
        )
    if up is None:
        with right:
            st.info("Upload an observation file to identify a material.")
        return None
    try:
        doc = identify_from_files(op_path, up.getvalue())
    except (OSError, ValueError, KeyError) as exc:
        with right:
            st.error(f"Could not identify a material: {exc}")
        return None
    with right:
        chk = doc["checks"]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Stress at rest (MPa)", f"{chk['stress_free_reference_max_abs_mpa']:.1e}"
        )
        c2.metric("Objectivity error", f"{chk['objectivity_rel_error']:.1e}")
        c3.metric("Inference (ms)", f"{doc['inference_ms']:.1f}")
        resp = doc["uniaxial_response"]
        fig = go.Figure(
            go.Scatter(x=resp["stretch"], y=resp["nominal_stress_mpa"], mode="lines")
        )
        fig.update_xaxes(title="Uniaxial stretch")
        fig.update_yaxes(title="Nominal stress (MPa)")
        fig.update_layout(height=340, margin={"t": 20, "b": 40, "l": 50, "r": 20})
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Claim level: {doc['claim_level']}")
        st.download_button(
            "Identification record (JSON, same schema as the capability)",
            data=json.dumps(doc, indent=2),
            file_name="amortized_identification.json",
            mime="application/json",
        )
    return doc
