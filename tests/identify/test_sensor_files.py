"""Sensor files: layouts, units, noise estimate and the observation contract."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from piginot.identify.contracts import (
    OBSERVATION_SCHEMA,
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.sensors import (
    detect_layout,
    parse_sensor_text,
    read_sensor_file,
    second_difference_sigma,
    write_gauge_table,
)

GAUGES = """# two rosette arms and a dial gauge
sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,value,unit,sigma
SG1,strain,20,5,10,1,0,0,250,microstrain,2
SG2,strain,20,5,10,0,1,0,-75,ue,2
D1,displacement,100,5,5,0,0,1,-1.2,mm,0.01
"""


def test_gauge_table_converts_units_and_keeps_sigma() -> None:
    obs = parse_sensor_text(GAUGES)
    assert obs.source["layout"] == "gauge-table"
    assert obs.count == 3
    sg1, sg2, d1 = obs.readings
    assert sg1.kind == "strain" and math.isclose(sg1.value, 2.5e-4)
    assert math.isclose(sg1.sigma or 0.0, 2.0e-6)
    assert math.isclose(sg2.value, -7.5e-5)
    assert d1.kind == "displacement" and math.isclose(d1.value, -1.2)
    assert obs.kinds() == {"displacement": 1, "strain": 2}


def test_dic_points_become_three_readings_held_out_together() -> None:
    text = "point_id,x_mm,y_mm,z_mm,ux_um,uy_um,uz_um,sigma_um\nP1,10,0,5,1,2,3,0.5\n"
    obs = parse_sensor_text(text)
    assert obs.source["layout"] == "dic-points"
    assert obs.count == 3
    assert {r.group for r in obs.readings} == {"P1"}
    assert math.isclose(obs.readings[2].value, 3.0e-3)
    assert math.isclose(obs.readings[0].sigma or 0.0, 5.0e-4)


def test_fibre_line_follows_the_fibre_and_estimates_its_noise() -> None:
    rows = ["x_mm,y_mm,z_mm,microstrain"]
    for i in range(40):
        x = 5.0 + 2.0 * i
        noise = 1.5 if i % 2 else -1.5
        rows.append(f"{x},5,10,{100.0 + 0.5 * x + noise}")
    obs = parse_sensor_text("\n".join(rows) + "\n")
    assert obs.source["layout"] == "fibre-line"
    assert all(abs(r.direction[0] - 1.0) < 1e-9 for r in obs.readings)
    assert obs.noise_estimate["sigma"] > 0.0
    assert "second" in str(obs.noise_estimate["method"])


def test_second_difference_sigma_recovers_white_noise() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    trend = np.linspace(0.0, 1.0e-3, 2000)
    sigma = second_difference_sigma(
        list(trend + rng.normal(scale=2.0e-6, size=trend.size))
    )
    assert sigma is not None and 1.6e-6 < sigma < 2.4e-6


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    obs = parse_sensor_text(GAUGES)
    path = tmp_path / "back.csv"
    write_gauge_table(path, obs.readings, comment="made by a test")
    again = read_sensor_file(path)
    assert again.count == obs.count
    for a, b in zip(obs.readings, again.readings, strict=True):
        assert a.sensor_id == b.sensor_id and a.kind == b.kind
        assert math.isclose(a.value, b.value, rel_tol=1e-8)
        assert a.sigma is not None and b.sigma is not None
        assert math.isclose(a.sigma, b.sigma, rel_tol=1e-6)
    assert again.source["file"] == "back.csv" and len(again.source["sha256"]) == 64


def test_observation_document_round_trips_and_hashes_stably() -> None:
    obs = parse_sensor_text(GAUGES)
    doc = obs.document()
    assert doc["schema"] == OBSERVATION_SCHEMA and doc["kind"] == "sensors"
    again = SensorObservation.from_document(json.loads(json.dumps(doc)))
    assert again.observation_sha256 == obs.observation_sha256


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,value,unit\nA,strain,0,0,0,1,0,0,5,furlongs\n",
            "unit",
        ),
        (
            "sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,value,unit\nA,strain,0,0,0,0,0,0,5,ue\n",
            "direction",
        ),
        (
            "sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,value,unit\nA,strain,0,0,0,1,0,0,5,ue\nA,strain,1,0,0,1,0,0,5,ue\n",
            "A",
        ),
        ("a,b,c\n1,2,3\n", "layout"),
    ],
)
def test_bad_files_are_refused_with_a_reason(text: str, message: str) -> None:
    with pytest.raises(ObservationError, match=message):
        parse_sensor_text(text)


def test_layout_detection() -> None:
    assert (
        detect_layout(
            [
                "sensor_id",
                "kind",
                "x_mm",
                "y_mm",
                "z_mm",
                "dx",
                "dy",
                "dz",
                "value",
                "unit",
            ]
        )
        == "gauge-table"
    )
    assert (
        detect_layout(["x_mm", "y_mm", "z_mm", "ux_mm", "uy_mm", "uz_mm"])
        == "dic-points"
    )
    assert detect_layout(["x_mm", "y_mm", "z_mm", "microstrain"]) == "fibre-line"


def test_reading_validates_its_own_values() -> None:
    with pytest.raises(ObservationError):
        SensorReading("x", "strain", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), float("nan"))
    with pytest.raises(ObservationError):
        SensorReading("x", "strain", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0, sigma=-1.0)
