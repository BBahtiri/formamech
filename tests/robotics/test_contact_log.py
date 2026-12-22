"""Slip and jams in a logged contact: known answers, MuJoCo, and what the log cannot say."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.robotics.bridges import (
    SimulatorWrenchTrace,
    import_simulator_wrench_trace,
)
from piginot.robotics.contact_log import ContactLogSettings, check_contact_log
from piginot.robotics.fingertip import FingertipLaw
from tests.robotics.test_fingertip import _hertz_law

DT = 0.002


def _trace(
    forces: Any, positions: Any = None, commanded: Any = None, dt: float = DT
) -> SimulatorWrenchTrace:
    f = np.asarray(forces, dtype=np.float64)
    return SimulatorWrenchTrace(
        source_simulator="test",
        body_name="tool",
        times_s=np.arange(len(f)) * dt,
        forces_n=f,
        torques_n_mm=np.zeros_like(f),
        peak_force_n=float(np.linalg.norm(f, axis=1).max()),
        peak_torque_n_mm=0.0,
        trace_sha256="0" * 64,
        positions_mm=None if positions is None else np.asarray(positions, dtype=float),
        commanded_mm=None if commanded is None else np.asarray(commanded, dtype=float),
    )


def _ramp(seconds: float = 2.0, press: float = 10.0) -> tuple[Any, Any]:
    """A steady press along -z while the sideways pull grows to 4 N at the end."""
    t = np.arange(round(seconds / DT)) * DT
    f = np.zeros((t.size, 3))
    f[:, 2] = -press
    f[:, 0] = 4.0 * t / seconds
    return t, f


def test_a_slip_starts_where_the_sideways_force_reaches_the_friction_limit() -> None:
    _, f = _ramp()
    doc = check_contact_log(_trace(f), ContactLogSettings(friction_mu=0.3))
    # More sideways force than friction can carry: not one surface with that friction.
    assert doc["contact"]["normal_axis"] == "z" and doc["verdict"] == "slip_unclear"
    assert doc["slip"]["one_surface"] is False
    # Cap the pull at the limit, as a sliding contact does.
    f[:, 0] = np.minimum(f[:, 0], 3.0)
    doc = check_contact_log(_trace(f), ContactLogSettings(friction_mu=0.3))
    assert doc["verdict"] == "slip"
    (event,) = doc["slip"]["events"]
    assert event["start_s"] == pytest.approx(0.95 * 3.0 / 4.0 * 2.0, abs=2 * DT)
    assert event["press_with_n"] == pytest.approx(10.0)
    assert doc["slip"]["friction_shown"] == pytest.approx(0.3)
    assert doc["slip"]["suggested_press_n"] == pytest.approx(15.0)
    # More friction, and the same log holds; it still says how hard it had to be pressed.
    held = check_contact_log(_trace(f), ContactLogSettings(friction_mu=0.6))
    assert held["verdict"] == "clear" and held["slip"]["events"] == []
    assert held["slip"]["highest_use_of_limit"] == pytest.approx(0.5)
    assert held["slip"]["press_with_at_least_n"] == pytest.approx(5.0)
    assert held["jam"]["checked"] is False and "x_cmd" in held["jam"]["reason"]


def test_single_spikes_and_a_sensor_offset_do_not_count_as_slip() -> None:
    t, f = _ramp()
    f[:, 0] = 1.0
    f[500, 0] = 9.0
    f[700, 2] = -400.0
    cfg = ContactLogSettings(friction_mu=0.3)
    doc = check_contact_log(_trace(f), cfg)
    assert doc["verdict"] == "clear"
    assert doc["contact"]["largest_pressing_force_n"] == pytest.approx(10.0)
    # Half a second of nothing, then the press: an offset of the sensor alone looks like slip.
    f = np.where((t < 0.5)[:, None], 0.0, [1.0, 0.0, -10.0]) + [2.5, 0.0, 0.0]
    assert check_contact_log(_trace(f), cfg)["verdict"] != "clear"
    zeroed = check_contact_log(
        _trace(f), ContactLogSettings(friction_mu=0.3, tare_s=0.4)
    )
    assert zeroed["verdict"] == "clear"
    assert zeroed["slip"]["friction_shown"] == pytest.approx(0.1)


def test_your_own_fingertip_lowers_the_limit_and_raises_the_press() -> None:
    law = FingertipLaw(_hertz_law())  # half slips at 0.775 of friction times squeeze
    _, f = _ramp(press=10.0)
    f[:, 0] = np.minimum(f[:, 0] * 1.25, 4.9)
    cfg = ContactLogSettings(friction_mu=law.friction_mu)
    assert check_contact_log(_trace(f), cfg)["verdict"] == "clear"
    doc = check_contact_log(_trace(f), cfg, fingertip=law)
    slip = doc["slip"]
    assert doc["verdict"] == "slip" and slip["limit"] == "own_fingertip"
    limit = 0.775 * law.friction_mu * 10.0
    assert slip["events"][0]["start_s"] == pytest.approx(limit / 5.0 * 2.0, abs=2 * DT)
    assert slip["press_with_at_least_n"] == pytest.approx(
        4.9 / 0.775 / law.friction_mu, rel=1e-6
    )
    assert slip["share_outside_measured_squeezes"] == 0.0
    # Pressed harder than the fingertip was measured, the plain friction limit takes over.
    hard = check_contact_log(_trace(8.0 * f), cfg, fingertip=law)
    assert hard["slip"]["share_outside_measured_squeezes"] == 1.0
    assert hard["verdict"] == "clear"
    assert hard["slip"]["press_with_at_least_n"] is None
    assert hard["slip"]["highest_use_of_limit"] == pytest.approx(
        4.9 / (law.friction_mu * 10.0), rel=1e-9
    )
    with pytest.raises(ValueError, match="measured with friction_mu"):
        check_contact_log(_trace(f), ContactLogSettings(friction_mu=0.2), fingertip=law)


def _insertion(stop_mm: float | None) -> tuple[Any, Any, Any]:
    """Push down at 20 mm/s; the part gives way with 5 N until it meets a stop."""
    t = np.arange(1000) * DT
    commanded = np.zeros((t.size, 3))
    commanded[:, 2] = -20.0 * np.minimum(t, 1.5)
    actual = commanded.copy()
    f = np.zeros((t.size, 3))
    f[t > 0.2, 2] = -5.0
    if stop_mm is not None:
        actual[:, 2] = np.maximum(commanded[:, 2], -stop_mm)
        f[:, 2] -= 2.0 * (actual - commanded)[:, 2]
    return f, actual, commanded


def test_a_jam_is_a_loaded_tool_that_stops_while_its_command_moves_on() -> None:
    f, actual, commanded = _insertion(stop_mm=16.0)
    doc = check_contact_log(_trace(f, actual, commanded))
    assert doc["verdict"] == "jam" and doc["jam"]["checked"]
    (event,) = doc["jam"]["events"]
    assert event["kind"] == "jam" and event["ended"] == "log_end"
    assert event["start_s"] == pytest.approx(0.8, abs=0.02)
    # It stays jammed after the command has reached its end, still pushing.
    assert event["end_s"] == pytest.approx(1.998)
    assert event["moved_mm"] < 0.3
    assert event["behind_mm"] == pytest.approx(14.0, abs=0.4)
    assert event["peak_force_n"] == pytest.approx(5.0 + 2.0 * 14.0)

    free = check_contact_log(_trace(*_insertion(stop_mm=None)))
    # Standing at the end of the stroke, pressed: a stall, not a jam.
    assert free["verdict"] == "clear"
    assert [e["kind"] for e in free["jam"]["events"]] == ["stall"]
    assert free["jam"]["events"][0]["start_s"] == pytest.approx(1.5, abs=0.02)

    # An end stop that the command overshoots by a little is an arrival, within the tolerance.
    seated = _trace(*_insertion(stop_mm=28.6))
    (stop,) = check_contact_log(seated)["jam"]["events"]
    assert stop["kind"] == "stall" and stop["behind_mm"] == pytest.approx(1.4, abs=0.4)
    fine = check_contact_log(seated, ContactLogSettings(jam_behind_mm=0.5))
    assert fine["verdict"] == "jam"

    unasked = check_contact_log(_trace(f, actual))
    assert unasked["verdict"] == "clear" and unasked["jam"]["checked"] is False
    assert "deliberate press" in unasked["jam"]["reason"]
    assert [e["kind"] for e in unasked["jam"]["events"]] == ["stall"]


def test_a_jam_that_comes_free_ends_there() -> None:
    f, actual, commanded = _insertion(stop_mm=16.0)
    loose = np.arange(1000) * DT > 1.3
    actual[loose] = commanded[loose]
    f[loose, 2] = -5.0
    (jam, stall) = check_contact_log(_trace(f, actual, commanded))["jam"]["events"]
    assert (jam["kind"], jam["ended"]) == ("jam", "moved")
    assert jam["end_s"] == pytest.approx(1.3, abs=0.01)
    assert stall["kind"] == "stall"


def test_logs_that_cannot_be_checked_say_why() -> None:
    _, f = _ramp()
    with pytest.raises(ValueError, match="zero throughout"):
        check_contact_log(_trace(0.0 * f))
    with pytest.raises(ValueError, match="presses along x"):
        check_contact_log(
            _trace(f), ContactLogSettings(normal_axis="x", contact_force_n=50.0)
        )
    with pytest.raises(ValueError, match="stall_window_s must be at least 0.3"):
        check_contact_log(_trace(f, dt=0.1))
    stuck = _trace(f)
    stuck.times_s[7] = stuck.times_s[6]
    with pytest.raises(ValueError, match="does not at sample 8"):
        check_contact_log(stuck)
    f[3, 1] = np.nan
    with pytest.raises(ValueError, match="without a number"):
        check_contact_log(_trace(f))
    for wrong in ({"friction_mu": 0.0}, {"safety_factor": 0.5}, {"tare_s": -1.0}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            ContactLogSettings(**wrong)


def test_a_log_file_brings_the_tool_position_along(tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    log.write_text(
        "t, fx, fy, fz, tz, x, y, z, x_cmd, y_cmd, z_cmd\n"
        "0.0, 0, 0, -1, 0.5, 0.1, 0, 0, 0.2, 0, 0\n"
        "0.1, 0, 0, -2, 0.5, 0.1, 0, 0, 0.3, 0, 0\n",
        encoding="utf-8",
    )
    trace = import_simulator_wrench_trace(log)
    assert trace.positions_mm is not None and trace.commanded_mm is not None
    assert trace.positions_mm[1, 0] == pytest.approx(100.0)
    assert trace.commanded_mm[1, 0] == pytest.approx(300.0)
    assert trace.peak_torque_n_mm == pytest.approx(500.0)
    assert trace.document()["has_commanded_position"] is True
    log.write_text("time,fx,fy,fz\n0,0,0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs the columns t, fx, fy, fz.*time"):
        import_simulator_wrench_trace(log)
    log.write_text("t,fx,fy,fz\n0,0,0,1\n1,0,,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sample 2 .* column 'fy'"):
        import_simulator_wrench_trace(log)


def test_mujoco_slides_where_the_log_says_it_slips() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><option timestep="0.001" cone="elliptic" impratio="100"/><worldbody>
        <geom type="plane" size="1 1 .1" friction="0.5"/>
        <body pos="0 0 0.0199"><freejoint/>
        <geom type="box" size=".05 .05 .02" mass="1" friction="0.5"/></body>
        </worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    rows, speeds = [], []
    for i in range(1500):
        # Reaches mu m g = 4.905 N at 1.317 s.
        data.xfrc_applied[1, 0] = min(max(6.0 * (i * 1e-3 - 0.5), 0.0), 5.2)
        mujoco.mj_step(model, data)
        force = np.zeros(3)
        for k in range(data.ncon):
            local = np.zeros(6)
            mujoco.mj_contactForce(model, data, k, local)
            force += data.contact[k].frame.reshape(3, 3).T @ local[:3]
        rows.append(force)
        speeds.append(float(data.qvel[0]))
    doc = check_contact_log(_trace(rows, dt=1e-3), ContactLogSettings(friction_mu=0.5))
    (event,) = doc["slip"]["events"]
    slides_from = 1e-3 * int(np.argmax(np.asarray(speeds) > 2e-3))
    # The check speaks up from 95% of the limit on, so a little before the block moves.
    assert 0.0 <= slides_from - event["start_s"] < 0.1
    assert event["end_s"] == pytest.approx(1.499)
    assert doc["slip"]["friction_shown"] == pytest.approx(0.5, rel=0.02)
