"""Units of capability arguments, checked where a call enters the harness.

Capability schemas name each argument's unit in its name (``load_n``,
``youngs_modulus_mpa``, ``duration_s``). That convention is now read once, here,
against the unit registry of :mod:`piginot.contracts.units`:

* :func:`argument_units` gives the unit of every numeric argument, from its name
  or from the capability's explicit ``units`` map (which also marks an argument
  that only looks like it has one, such as a CUSUM ``k``, as unitless);
* ``discover.describe`` lists them under ``units`` with the dimension and the
  QUDT unit IRI, so an agent, the Workbench and other tools read the same table;
* :func:`coerce_quantities` lets a caller pass ``{"value": 2.5, "unit": "kN"}``
  for an argument in ``N``: it is converted to the argument's own unit (2500.0)
  before the schema is checked, and a quantity of the wrong dimension (a length
  for a force) is refused with ``UNIT_MISMATCH`` before anything runs.

A plain number still means the argument's own unit, as before.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

from piginot.contracts.errors import UnitMismatchError, UnsupportedUnitError
from piginot.contracts.units import Unit, convert

#: Name suffix -> unit, longest first so ``_n_per_mm`` wins over ``_mm``.
#: Only suffixes that cannot mean anything else are listed: ``_k`` (a CUSUM
#: parameter here, not kelvin), ``_nm`` (newton metre or nanometre) and ``_min``
#: (minutes or a minimum) are left out on purpose.
SUFFIX_UNITS: Final[tuple[tuple[str, Unit], ...]] = (
    ("_g_per_cm3", Unit.G_PER_CM3),
    ("_kg_per_m3", Unit.KG_PER_M3),
    ("_kg_m3", Unit.KG_PER_M3),
    ("_n_per_mm", Unit.N_PER_MM),
    ("_n_per_m", Unit.N_PER_M),
    ("_n_mm", Unit.N_MM),
    ("_nmm", Unit.N_MM),
    ("_n_m", Unit.N_M),
    ("_mpa", Unit.MPA),
    ("_gpa", Unit.GPA),
    ("_kpa", Unit.KPA),
    ("_pa", Unit.PA),
    ("_mm", Unit.MM),
    ("_cm", Unit.CM),
    ("_kn", Unit.KN),
    ("_n", Unit.N),
    ("_seconds", Unit.S),
    ("_ms", Unit.MS),
    ("_s", Unit.S),
    ("_khz", Unit.KHZ),
    ("_mhz", Unit.MHZ),
    ("_hz", Unit.HZ),
    ("_kg", Unit.KG),
    ("_deg", Unit.DEG),
    ("_rad", Unit.RAD),
)

#: QUDT unit IRIs (https://qudt.org/vocab/unit/). Units QUDT has no entry for
#: (newton millimetre) are left out rather than guessed.
QUDT_UNIT_IRIS: Final[Mapping[Unit, str]] = {
    unit: f"http://qudt.org/vocab/unit/{name}"
    for unit, name in {
        Unit.ONE: "UNITLESS",
        Unit.MM: "MilliM",
        Unit.CM: "CentiM",
        Unit.M: "M",
        Unit.N: "N",
        Unit.KN: "KiloN",
        Unit.PA: "PA",
        Unit.KPA: "KiloPA",
        Unit.MPA: "MegaPA",
        Unit.GPA: "GigaPA",
        Unit.N_M: "N-M",
        Unit.J: "J",
        Unit.DEG: "DEG",
        Unit.RAD: "RAD",
        Unit.S: "SEC",
        Unit.MS: "MilliSEC",
        Unit.MIN: "MIN",
        Unit.H: "HR",
        Unit.KG: "KiloGM",
        Unit.G: "GM",
        Unit.T: "TONNE",
        Unit.HZ: "HZ",
        Unit.KHZ: "KiloHZ",
        Unit.MHZ: "MegaHZ",
        Unit.KG_PER_M3: "KiloGM-PER-M3",
        Unit.G_PER_CM3: "GM-PER-CentiM3",
        Unit.N_PER_MM: "N-PER-MilliM",
        Unit.N_PER_M: "N-PER-M",
    }.items()
}

#: Other spellings a caller may use for a unit. Matching is exact: ``mm`` and
#: ``Mm`` or ``mPa`` and ``MPa`` are different units, so case is never folded.
UNIT_ALIASES: Final[Mapping[str, Unit]] = {
    "N*mm": Unit.N_MM,
    "N.mm": Unit.N_MM,
    "N mm": Unit.N_MM,
    "Nmm": Unit.N_MM,
    "N*m": Unit.N_M,
    "N.m": Unit.N_M,
    "N m": Unit.N_M,
    "Nm": Unit.N_M,
    "kg/m3": Unit.KG_PER_M3,
    "kg/m^3": Unit.KG_PER_M3,
    "g/cm3": Unit.G_PER_CM3,
    "g/cm^3": Unit.G_PER_CM3,
    "°": Unit.DEG,
    "degree": Unit.DEG,
    "degrees": Unit.DEG,
    "sec": Unit.S,
    "second": Unit.S,
    "seconds": Unit.S,
    "1/s": Unit.HZ,
    "": Unit.ONE,
}

_BY_SYMBOL: Final[Mapping[str, Unit]] = {u.value: u for u in Unit}

UNIT_MISMATCH_HINT: Final = (
    'Pass the number in the argument\'s own unit, or {"value": v, "unit": u} '
    "with a unit of the same dimension; discover.describe lists each argument's "
    "unit under 'units'."
)


def parse_unit(text: object) -> Unit:
    """The registry unit a caller named; refuses anything not listed."""
    if not isinstance(text, str):
        raise UnsupportedUnitError("a unit must be a string such as 'mm' or 'kN'")
    key = text.strip()
    unit = _BY_SYMBOL.get(key) or UNIT_ALIASES.get(key)
    if unit is None:
        known = ", ".join(sorted(_BY_SYMBOL))
        raise UnsupportedUnitError(f"unknown unit {text!r}; known units: {known}")
    return unit


def _numeric(ps: Mapping[str, Any]) -> bool:
    if ps.get("type") in ("number", "integer"):
        return True
    items = ps.get("items")
    return (
        ps.get("type") == "array"
        and isinstance(items, Mapping)
        and items.get("type") in ("number", "integer")
    )


#: Name parts that are themselves units: ``speed_mm_s`` is mm/s and
#: ``damping_n_s_per_mm`` is N·s/mm, neither of which is in the registry, so
#: such names get no unit rather than the unit of their last part.
_UNIT_TOKENS: Final = frozenset(
    {"mm", "cm", "m", "n", "kn", "s", "ms", "deg", "rad", "kg", "g", "hz", "pa", "mpa"}
)


def unit_from_name(name: str) -> Unit | None:
    """The unit an argument's name ends in, or None when there is none or it is compound."""
    for suffix, unit in SUFFIX_UNITS:
        if name.endswith(suffix) and len(name) > len(suffix):
            if "_per_" in name and "_per_" not in suffix:
                return None
            if name[: -len(suffix)].rsplit("_", 1)[-1] in _UNIT_TOKENS:
                return None
            return unit
    return None


def argument_units(
    schema: Mapping[str, Any], overrides: Mapping[str, str | None] | None = None
) -> dict[str, Unit]:
    """Unit of each numeric argument, by dotted path (``material.youngs_modulus_mpa``).

    ``overrides`` maps a path to a unit symbol, or to None for an argument whose
    name only looks like it carries a unit.
    """
    out: dict[str, Unit] = {}
    over = dict(overrides or {})

    def walk(props: Mapping[str, Any], prefix: str) -> None:
        for name, ps in props.items():
            if not isinstance(ps, Mapping):
                continue
            path = f"{prefix}{name}"
            if path in over:
                symbol = over[path]
                if symbol is not None:
                    out[path] = parse_unit(symbol)
            elif _numeric(ps):
                unit = unit_from_name(str(name))
                if unit is not None:
                    out[path] = unit
            sub = ps.get("properties")
            if ps.get("type") == "object" and isinstance(sub, Mapping):
                walk(sub, f"{path}.")

    walk(schema.get("properties", {}) or {}, "")
    unknown = sorted(set(over) - _all_paths(schema))
    if unknown:
        raise ValueError(
            f"units given for arguments the schema does not have: {unknown}"
        )
    return out


def _all_paths(schema: Mapping[str, Any]) -> set[str]:
    paths: set[str] = set()

    def walk(props: Mapping[str, Any], prefix: str) -> None:
        for name, ps in props.items():
            paths.add(f"{prefix}{name}")
            if isinstance(ps, Mapping) and isinstance(ps.get("properties"), Mapping):
                walk(ps["properties"], f"{prefix}{name}.")

    walk(schema.get("properties", {}) or {}, "")
    return paths


def units_descriptor(units: Mapping[str, Unit]) -> dict[str, dict[str, Any]]:
    """The ``units`` block of ``discover.describe``."""
    return {
        path: {
            "unit": unit.value,
            "dimension": unit.dimension.value,
            "qudt": QUDT_UNIT_IRIS.get(unit),
        }
        for path, unit in sorted(units.items())
    }


def _is_quantity(value: object) -> bool:
    return isinstance(value, Mapping) and set(value) == {"value", "unit"}


def _convert_one(
    path: str, raw: object, source: Unit, target: Unit, integer: bool
) -> Any:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"argument {path!r}: a quantity's value must be a number")
    if not math.isfinite(float(raw)):
        raise ValueError(f"argument {path!r} must be finite")
    try:
        value = convert(float(raw), source, target)
    except UnitMismatchError as exc:
        raise UnitMismatchError(
            f"argument {path!r} is in {target.value} ({target.dimension.value}): {exc}"
        ) from exc
    if integer:
        if abs(value - round(value)) > 1e-9 * max(1.0, abs(value)):
            raise ValueError(
                f"argument {path!r} takes a whole number of {target.value}; "
                f"{raw} {source.value} is {value} {target.value}"
            )
        return int(round(value))
    return value


def coerce_quantities(
    capability: str,
    schema: Mapping[str, Any],
    args: Mapping[str, Any],
    units: Mapping[str, Unit],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Arguments with each ``{value, unit}`` converted to the argument's own unit.

    Returns the new arguments and, per converted path, what was given and what
    the capability receives. Arguments without a quantity pass unchanged.
    """
    conversions: dict[str, dict[str, Any]] = {}

    def walk(
        values: Mapping[str, Any], props: Mapping[str, Any], prefix: str
    ) -> dict[str, Any]:
        out = dict(values)
        for name, value in values.items():
            path = f"{prefix}{name}"
            ps = props.get(name)
            if not isinstance(ps, Mapping):
                continue
            if _is_quantity(value):
                target = units.get(path)
                if target is None:
                    raise ValueError(
                        f"capability {capability!r}: argument {path!r} has no unit; "
                        "pass a plain number"
                    )
                source = parse_unit(value["unit"])
                integer = ps.get("type") == "integer" or (
                    isinstance(ps.get("items"), Mapping)
                    and ps["items"].get("type") == "integer"
                )
                raw = value["value"]
                if ps.get("type") == "array":
                    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                        raise TypeError(
                            f"argument {path!r}: a quantity's value must be a list here"
                        )
                    converted: Any = [
                        _convert_one(path, x, source, target, integer) for x in raw
                    ]
                else:
                    converted = _convert_one(path, raw, source, target, integer)
                out[name] = converted
                conversions[path] = {
                    "given": {"value": raw, "unit": source.value},
                    "value": converted,
                    "unit": target.value,
                }
            elif isinstance(value, Mapping) and isinstance(
                ps.get("properties"), Mapping
            ):
                out[name] = walk(value, ps["properties"], f"{path}.")
        return out

    new_args = walk(args, schema.get("properties", {}) or {}, "")
    return new_args, conversions


__all__ = (
    "QUDT_UNIT_IRIS",
    "SUFFIX_UNITS",
    "UNIT_ALIASES",
    "UNIT_MISMATCH_HINT",
    "argument_units",
    "coerce_quantities",
    "parse_unit",
    "unit_from_name",
    "units_descriptor",
)
