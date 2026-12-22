"""Units of capability arguments, checked where a call enters the harness."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from piginot.contracts.errors import UnitMismatchError, UnsupportedUnitError
from piginot.contracts.units import Dimension, Quantity, Unit, convert
from piginot.harness import FormaMechAgentHarness
from piginot.harness.catalog import build_default_registry
from piginot.harness.units import (
    QUDT_UNIT_IRIS,
    argument_units,
    coerce_quantities,
    parse_unit,
    unit_from_name,
)


@pytest.mark.parametrize(
    ("value", "source", "target", "expected"),
    [
        (0.06, Unit.M, Unit.MM, 60.0),
        (2.5, Unit.KN, Unit.N, 2500.0),
        (210.0, Unit.GPA, Unit.MPA, 210_000.0),
        (7.85, Unit.G_PER_CM3, Unit.KG_PER_M3, 7850.0),
        (1500.0, Unit.N_PER_M, Unit.N_PER_MM, 1.5),
        (250.0, Unit.MS, Unit.S, 0.25),
        (2.0, Unit.H, Unit.S, 7200.0),
        (1.2, Unit.KHZ, Unit.HZ, 1200.0),
        (500.0, Unit.G, Unit.KG, 0.5),
        (3.0, Unit.N_M, Unit.N_MM, 3000.0),
    ],
)
def test_conversions_are_exact_in_decimal(
    value: float, source: Unit, target: Unit, expected: float
) -> None:
    assert convert(value, source, target) == expected


def test_radians_to_degrees() -> None:
    assert math.isclose(convert(math.pi, Unit.RAD, Unit.DEG), 180.0, rel_tol=1e-15)


def test_a_conversion_across_dimensions_is_refused() -> None:
    with pytest.raises(UnitMismatchError, match="force"):
        convert(1.0, Unit.N, Unit.MM)
    with pytest.raises(UnitMismatchError):
        Quantity(1.0, Unit.S).to_canonical(expected_dimension=Dimension.LENGTH)
    assert Quantity(90.0, Unit.MIN).to_unit(Unit.H) == 1.5


def test_units_are_parsed_exactly_and_case_is_never_folded() -> None:
    assert parse_unit("kN") is Unit.KN
    assert parse_unit("N*mm") is Unit.N_MM
    assert parse_unit("kg/m3") is Unit.KG_PER_M3
    for wrong in ("KN", "mpa", "furlong", 3):
        with pytest.raises(UnsupportedUnitError):
            parse_unit(wrong)


@pytest.mark.parametrize(
    ("name", "unit"),
    [
        ("youngs_modulus_mpa", Unit.MPA),
        ("load_n", Unit.N),
        ("tip_load_y_n", Unit.N),
        ("duration_s", Unit.S),
        ("fem_seconds", Unit.S),
        ("density_g_per_cm3", Unit.G_PER_CM3),
        ("density_kg_m3", Unit.KG_PER_M3),
        ("k1_n_per_mm", Unit.N_PER_MM),
        ("stiffness_xyz_n_per_m", Unit.N_PER_M),
        ("target_frequencies_hz", Unit.HZ),
        ("void_half_angle_deg", Unit.DEG),
        # Compound units the registry does not list get no unit, not a wrong one.
        ("speed_mm_s", None),
        ("gyro_noise_deg_s", None),
        ("damping_n_s_per_mm", None),
        # Ambiguous suffixes are not read as units.
        ("cusum_k", None),
        ("ft_torque_noise_nm", None),
        ("load_min", None),
        ("poisson_ratio", None),
    ],
)
def test_units_from_names(name: str, unit: Unit | None) -> None:
    assert unit_from_name(name) is unit


def test_every_capability_argument_unit_resolves() -> None:
    reg = build_default_registry()
    seen = 0
    for name in reg.names():
        spec, _ = reg.get(name)
        units = spec.argument_units()
        seen += len(units)
        descriptor = spec.full_descriptor()["units"]
        assert set(descriptor) == set(units)
        for row in descriptor.values():
            assert row["dimension"] in {d.value for d in Dimension}
    assert seen > 250
    scale = reg.get("robotics.import_wrench_trace")[0].argument_units()
    assert "torque_unit_scale_to_n_mm" not in scale
    scale = reg.get("robotics.contact_log_check")[0].argument_units()
    assert "length_unit_scale_to_mm" not in scale


def test_qudt_iris_name_real_units() -> None:
    for unit, iri in QUDT_UNIT_IRIS.items():
        assert iri.startswith("http://qudt.org/vocab/unit/"), unit
    assert QUDT_UNIT_IRIS[Unit.MPA].endswith("/MegaPA")
    assert Unit.N_MM not in QUDT_UNIT_IRIS  # QUDT has no newton millimetre


def test_nested_and_array_quantities_are_converted() -> None:
    schema = {
        "type": "object",
        "properties": {
            "material": {
                "type": "object",
                "properties": {"youngs_modulus_mpa": {"type": "number"}},
            },
            "target_frequencies_hz": {"type": "array", "items": {"type": "number"}},
            "num_modes": {"type": "integer"},
            "lx_mm": {"type": "integer"},
        },
    }
    units = argument_units(schema)
    args, conv = coerce_quantities(
        "x",
        schema,
        {
            "material": {"youngs_modulus_mpa": {"value": 70, "unit": "GPa"}},
            "target_frequencies_hz": {"value": [1, 2.5], "unit": "kHz"},
            "lx_mm": {"value": 0.02, "unit": "m"},
            "num_modes": 4,
        },
        units,
    )
    assert args["material"]["youngs_modulus_mpa"] == 70_000.0
    assert args["target_frequencies_hz"] == [1000.0, 2500.0]
    assert args["lx_mm"] == 20 and isinstance(args["lx_mm"], int)
    assert set(conv) == {
        "material.youngs_modulus_mpa",
        "target_frequencies_hz",
        "lx_mm",
    }
    assert conv["lx_mm"]["given"] == {"value": 0.02, "unit": "m"}

    with pytest.raises(ValueError, match="whole number"):
        coerce_quantities("x", schema, {"lx_mm": {"value": 1.55, "unit": "cm"}}, units)
    with pytest.raises(ValueError, match="has no unit"):
        coerce_quantities("x", schema, {"num_modes": {"value": 4, "unit": "1"}}, units)


def test_the_harness_converts_records_and_refuses(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path / "ws")
    env = h.invoke(
        "fem.solve_timoshenko_beam_3d",
        {
            "length_mm": {"value": 0.06, "unit": "m"},
            "tip_load_y_n": {"value": 0.1, "unit": "kN"},
        },
    )
    assert env.ok, env.error_message
    plain = h.invoke(
        "fem.solve_timoshenko_beam_3d", {"length_mm": 60.0, "tip_load_y_n": 100.0}
    )
    assert plain.ok
    assert env.result is not None and plain.result is not None
    assert env.result == plain.result or env.receipt_sha256 == plain.receipt_sha256
    entry = h.read_ledger()[0]
    assert entry["arguments"] == {"length_mm": 60.0, "tip_load_y_n": 100.0}
    assert entry["resolved_arguments"]["unit_conversions"]["tip_load_y_n"] == {
        "given": {"value": 0.1, "unit": "kN"},
        "value": 100.0,
        "unit": "N",
    }

    used = h.fem_solves_used
    wrong = h.invoke(
        "fem.solve_timoshenko_beam_3d", {"length_mm": {"value": 5, "unit": "N"}}
    )
    assert wrong.ok is False and wrong.error_code == "UNIT_MISMATCH"
    assert "length" in (wrong.error_message or "") and "force" in (
        wrong.error_message or ""
    )
    assert "discover.describe" in (wrong.recovery_hint or "")
    unknown = h.invoke(
        "fem.solve_timoshenko_beam_3d", {"length_mm": {"value": 5, "unit": "ft"}}
    )
    assert unknown.error_code == "UNIT_MISMATCH"
    assert h.fem_solves_used == used  # refused before any solve

    plan = h.check_plan(
        [
            {
                "capability": "fem.solve_timoshenko_beam_3d",
                "arguments": {"length_mm": {"value": 1, "unit": "s"}},
            }
        ]
    )
    assert plan["verdict"] == "BLOCKED"
    assert plan["steps"][0]["status"] == "invalid_arguments"
