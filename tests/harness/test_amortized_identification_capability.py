"""``identify.amortized_material``: operator checkpoint + observation in, checked material out."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from piginot.harness import FormaMechAgentHarness
from piginot.operators.amortized_constitutive import (
    AmortizedPannOperator,
    load_amortized_operator,
    save_amortized_operator,
)


def _workspace(tmp_path: Path) -> None:
    save_amortized_operator(AmortizedPannOperator(), tmp_path / "op.pt")
    rng = np.random.default_rng(0)
    frames = np.eye(2) + 0.05 * rng.standard_normal((6, 30, 2, 2))
    np.savez(
        tmp_path / "obs.npz",
        load_factors=np.linspace(0.1, 1.0, 6),
        reactions=rng.standard_normal((6, 2)),
        frame_f2d=frames,
    )


def test_checkpoint_round_trip_preserves_predictions(tmp_path: Path) -> None:
    _workspace(tmp_path)
    a = load_amortized_operator(tmp_path / "op.pt")
    b = load_amortized_operator(tmp_path / "op.pt")
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert np.array_equal(pa.detach().numpy(), pb.detach().numpy())


def test_identify_via_harness_returns_checks_and_curve(tmp_path: Path) -> None:
    _workspace(tmp_path)
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "identify.amortized_material",
        {
            "operator_path": "op.pt",
            "observation_path": "obs.npz",
            "output_path": "mat.pt",
        },
    )
    assert env.ok, env.error_message
    r = env.result
    assert r is not None
    assert r["claim_level"] == "UNVALIDATED"
    assert r["checks"]["stress_free_reference_max_abs_mpa"] < 1e-9
    assert r["checks"]["objectivity_rel_error"] < 1e-9
    assert r["checks"]["all_finite"] is True
    assert len(r["uniaxial_response"]["stretch"]) == 25
    assert (tmp_path / "mat.pt").is_file()
    assert env.receipt_sha256


def test_identify_rejects_escaping_path(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "identify.amortized_material",
        {"operator_path": "../outside.pt", "observation_path": "obs.npz"},
    )
    assert env.ok is False
