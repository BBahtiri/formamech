"""Paderborn bushing data: decoding, checksums, the bundled table, your own CSV."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from piginot.datasets import paderborn_bushings as pb


def test_semicolon_table_with_german_decimals_and_overrange() -> None:
    raw = "Zeit;Kanal A;Kanal B\n(s);(V);(V)\n\n0,0;1,5;-0,25\n0,1;∞;0,5\n0,2;-∞;1,0\n".encode()
    data = pb._parse_semicolon_table(raw, 3)
    assert data.shape == (3, 3)
    assert data[0].tolist() == [0.0, 1.5, -0.25]
    assert math.isnan(data[1, 1]) and math.isnan(data[2, 1])
    finite, dropped = pb._finite_rows(data)
    assert dropped == 2 and finite.shape == (1, 3)


def test_frequency_and_first_harmonic_of_a_clean_signal() -> None:
    t = np.arange(0.0, 2.0, 1.0e-4)
    f0 = 47.3  # off the nominal 50 Hz, like the test rig
    y = (
        2.0 * np.cos(2 * np.pi * f0 * t + 0.3)
        + 0.1 * np.cos(3 * 2 * np.pi * f0 * t)
        + 0.05 * t
    )
    f = pb.estimate_frequency(t, y, 50.0)
    assert f == pytest.approx(f0, rel=1e-5)
    h = pb.first_harmonic(t, y, f)
    assert abs(h.phasor) == pytest.approx(2.0, rel=1e-4)
    assert np.angle(h.phasor) == pytest.approx(0.3, abs=1e-3)
    assert h.third_harmonic_ratio == pytest.approx(0.05, rel=1e-2)


def test_archive_checksum_is_enforced(tmp_path: Path) -> None:
    bogus = tmp_path / "bush1.zip"
    bogus.write_bytes(b"not the archive")
    report = pb.verify_archive(bogus)
    assert report["ok"] is False
    assert report["md5_expected"] == pb.ARCHIVES["bush1.zip"][1]
    with pytest.raises(ValueError):
        pb.verify_archive(tmp_path / "other.zip")


def test_bundled_table_covers_the_published_matrix() -> None:
    doc = pb.load_bundled_characteristics()
    assert doc["dataset"]["doi"] == pb.DATASET_DOI
    assert "CC" in doc["dataset"]["license"]
    for bushing, n_specimens in (
        ("bush1", 3),
        ("bush2", 3),
        ("bush3", 4),
        ("bush4", 4),
    ):
        specs = pb.specimens(doc, bushing)
        assert len(specs) == n_specimens
        pts = pb.characteristic_points(doc, bushing, [specs[0]])
        assert len(pts) == 8 * 21
        assert all(
            p.dynamic_stiffness_n_per_mm > 0.0 and 0.0 < p.loss_angle_deg < 45.0
            for p in pts
        )
    # The bushings are stiff parts: tens of kN/mm.
    p = pb.characteristic_points(doc, "bush1", ["DYN1"])[0]
    assert 5.0e3 < p.dynamic_stiffness_n_per_mm < 1.0e5


def test_points_from_csv() -> None:
    text = "amplitude_mm;frequency_hz;dynamic_stiffness_n_per_mm;loss_angle_deg\n0.1;10;20000;6\n0.1;20;21000;6.5\n"
    pts = pb.points_from_csv(text)
    assert [p.frequency_hz for p in pts] == [10.0, 20.0]
    assert pts[0].loss_factor == pytest.approx(math.tan(math.radians(6.0)))
    with pytest.raises(ValueError, match="columns"):
        pb.points_from_csv("a,b\n1,2\n")
