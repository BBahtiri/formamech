"""Joint drive identification from a log: parsing, friction, transmission, verdicts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.contracts.canonical import canonical_json_bytes
from piginot.identify.contracts import ObservationError
from piginot.identify.joint_drives import (
    DriveFitConfig,
    _fit_compliance,
    contiguous_folds,
    identified_drives,
    identify_joint_drives,
    joint_log_csv,
    read_joint_log,
)

RATE = 500.0


def _motion(
    duration: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(int(duration * RATE) + 1) / RATE
    w = 2 * math.pi / 4.0
    q = 0.3 * np.sin(w * t) + 0.1 * np.sin(3 * w * t + 1.0)
    qd = 0.3 * w * np.cos(w * t) + 0.3 * w * np.cos(3 * w * t + 1.0)
    qdd = -0.3 * w * w * np.sin(w * t) - 0.9 * w * w * np.sin(3 * w * t + 1.0)
    return t, q, qd, qdd


def _friction_log(seed: int = 0) -> str:
    """One joint, no links: torque = rotor inertia * acc + viscous * v + Coulomb * sign(v)."""
    t, q, qd, qdd = _motion()
    rng = np.random.default_rng(seed)
    tau = 0.02 * qdd + 0.4 * qd + 1.5 * np.tanh(qd / 1e-3) + rng.normal(0, 0.01, t.size)
    return joint_log_csv(["j"], t, q[:, None], tau[:, None], {})


def test_reads_units_and_writes_the_same_format() -> None:
    text = "time_s,q_a_deg,tau_a_nm,motor_a_deg\n" + "\n".join(
        f"{i / 200:.4f},{i * 0.1},{0.5},{i * 0.1 + 0.01}" for i in range(1000)
    )
    log = read_joint_log(text)
    assert log.joints == ("a",)
    assert log.q[10, 0] == pytest.approx(math.radians(1.0))
    assert log.motor["a"][10] == pytest.approx(math.radians(1.01))
    assert log.sample_rate_hz == pytest.approx(200.0)
    assert len(log.csv_sha256) == 64
    back = read_joint_log(
        joint_log_csv(log.joints, log.time_s, log.q, log.tau, dict(log.motor))
    )
    np.testing.assert_allclose(back.q, log.q, rtol=1e-8)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (
            "time_s,q_a_furlong,tau_a_nm\n"
            + "\n".join(f"{i / 100},0,0" for i in range(500)),
            "unit",
        ),
        (
            "time_s,q_a_rad\n" + "\n".join(f"{i / 100},0" for i in range(500)),
            "no tau_ column",
        ),
        (
            "time_s,q_a_rad,tau_a_nm\n"
            + "\n".join(
                f"{(i + (0.5 if i == 50 else 0)) / 100},0,0" for i in range(500)
            ),
            "spaced",
        ),
    ],
)
def test_refuses_a_malformed_log(text: str, match: str) -> None:
    with pytest.raises(ObservationError, match=match):
        read_joint_log(text)


def test_recovers_rotor_inertia_and_friction_without_a_robot() -> None:
    log = read_joint_log(_friction_log())
    report = identify_joint_drives(log)
    row = report["joints"][0]
    assert row["verdict"] == "IDENTIFIED", row["reasons"]
    e = row["friction"]["estimate"]
    assert e["rotor_inertia_kgm2"]["value"] == pytest.approx(0.02, rel=0.1)
    assert e["viscous_nms"]["value"] == pytest.approx(0.4, rel=0.05)
    assert e["coulomb_nm"]["value"] == pytest.approx(1.5, rel=0.03)
    # The spread includes the smoothing check, and the truth lies within it.
    for key, true in (("viscous_nms", 0.4), ("coulomb_nm", 1.5)):
        assert abs(e[key]["value"] - true) < 3.0 * e[key]["std"]
    assert row["compliance"] is None and row["warnings"]
    drives = identified_drives(report)
    assert [d.joint for d in drives] == ["j"]
    # Every number in the report is finite, so it has a receipt.
    assert len(report["receipt_sha256"]) == 64
    canonical_json_bytes(report)


def test_refuses_a_joint_that_barely_moves() -> None:
    t = np.arange(3000) / RATE
    q = 1e-4 * np.sin(t)
    text = joint_log_csv(["j"], t, q[:, None], np.zeros((t.size, 1)), {})
    report = identify_joint_drives(read_joint_log(text))
    assert report["verdict"] == "REFUSED"
    assert "barely moves" in report["joints"][0]["reasons"][0]
    assert identified_drives(report) == []


def _deflection(two_sided: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(8000) / RATE
    mid = 0.0 if two_sided else 0.0025
    delta = (
        mid
        + 0.002 * np.sin(2 * math.pi * 0.5 * t)
        + 0.0006 * np.sin(2 * math.pi * 1.7 * t)
    )
    ddot = np.gradient(delta, 1 / RATE)
    return t, delta, ddot


def _two_stage(delta: np.ndarray, ddot: np.ndarray) -> np.ndarray:
    a = np.abs(delta)
    k1, k2, d1 = 6000.0, 11000.0, 0.001
    mag = np.where(a <= d1, k1 * a, k1 * d1 + k2 * (a - d1))
    return np.sign(delta) * mag + 2.0 * ddot


def test_fits_a_two_stage_transmission_and_prefers_the_simplest() -> None:
    _, delta, ddot = _deflection(two_sided=True)
    y = _two_stage(delta, ddot)
    chosen, _, fits, unsupported, unphysical = _fit_compliance(
        delta, ddot, y, contiguous_folds(delta.size, 5), DriveFitConfig()
    )
    assert chosen.name == "two-stage spring"
    assert chosen.coef[0] == pytest.approx(6000.0, rel=1e-3)
    assert chosen.coef[0] + chosen.coef[2] == pytest.approx(11000.0, rel=1e-3)
    assert chosen.hyper["knee_1_rad"] == pytest.approx(0.001, rel=1e-2)
    assert chosen.coef[1] == pytest.approx(2.0, rel=1e-2)
    assert len(fits) == 12 and "two-stage spring" not in unsupported


def test_will_not_choose_free_play_the_log_cannot_see() -> None:
    _, delta, ddot = _deflection(two_sided=False)
    y = _two_stage(delta, ddot)
    chosen, _, _, unsupported, _ = _fit_compliance(
        delta, ddot, y, contiguous_folds(delta.size, 5), DriveFitConfig()
    )
    assert "with backlash" not in chosen.name
    reasons = [unsupported[n] for n in unsupported if "backlash" in n]
    assert reasons and all("changes sign" in r for r in reasons)
