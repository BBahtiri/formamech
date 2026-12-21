"""Explicit dimensional quantities and conversion to PI-GINOT canonical units."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import ClassVar, Final

from piginot.contracts.errors import (
    BareDimensionalValueError,
    ContractValidationError,
    NonFiniteNumberError,
    UnitMismatchError,
)


class Dimension(Enum):
    """Physical dimensions admitted by the S2 vocabulary."""

    DIMENSIONLESS = "dimensionless"
    LENGTH = "length"
    FORCE = "force"
    STRESS = "stress"
    MOMENT = "moment"
    ENERGY = "energy"
    ANGLE = "angle"
    TIME = "time"
    MASS = "mass"
    FREQUENCY = "frequency"
    DENSITY = "density"
    STIFFNESS = "stiffness"


class Unit(Enum):
    """Finite unit registry; no unit inference or free-form parsing is allowed."""

    ONE = "1"
    MM = "mm"
    CM = "cm"
    M = "m"
    N = "N"
    KN = "kN"
    PA = "Pa"
    KPA = "kPa"
    MPA = "MPa"
    GPA = "GPa"
    N_MM = "N·mm"
    N_M = "N·m"
    J = "J"
    DEG = "deg"
    RAD = "rad"
    S = "s"
    MS = "ms"
    MIN = "min"
    H = "h"
    KG = "kg"
    G = "g"
    T = "t"
    HZ = "Hz"
    KHZ = "kHz"
    MHZ = "MHz"
    KG_PER_M3 = "kg/m³"
    G_PER_CM3 = "g/cm³"
    N_PER_MM = "N/mm"
    N_PER_M = "N/m"

    @property
    def dimension(self) -> Dimension:
        return _UNIT_DEFINITIONS[self][0]

    @property
    def canonical_unit(self) -> Unit:
        return _UNIT_DEFINITIONS[self][1]

    @property
    def canonical_factor(self) -> float:
        return _UNIT_DEFINITIONS[self][2]

    @property
    def is_canonical(self) -> bool:
        return self is self.canonical_unit

    def supports_dimension(self, dimension: Dimension) -> bool:
        return dimension in _UNIT_DIMENSIONS[self]


_UNIT_DEFINITIONS: Final[dict[Unit, tuple[Dimension, Unit, float]]] = {
    Unit.ONE: (Dimension.DIMENSIONLESS, Unit.ONE, 1.0),
    Unit.MM: (Dimension.LENGTH, Unit.MM, 1.0),
    Unit.CM: (Dimension.LENGTH, Unit.MM, 10.0),
    Unit.M: (Dimension.LENGTH, Unit.MM, 1000.0),
    Unit.N: (Dimension.FORCE, Unit.N, 1.0),
    Unit.KN: (Dimension.FORCE, Unit.N, 1000.0),
    Unit.PA: (Dimension.STRESS, Unit.MPA, 1e-6),
    Unit.KPA: (Dimension.STRESS, Unit.MPA, 1e-3),
    Unit.MPA: (Dimension.STRESS, Unit.MPA, 1.0),
    Unit.GPA: (Dimension.STRESS, Unit.MPA, 1000.0),
    Unit.N_MM: (Dimension.MOMENT, Unit.N_MM, 1.0),
    Unit.N_M: (Dimension.MOMENT, Unit.N_MM, 1000.0),
    Unit.J: (Dimension.ENERGY, Unit.N_MM, 1000.0),
    Unit.DEG: (Dimension.ANGLE, Unit.DEG, 1.0),
    Unit.RAD: (Dimension.ANGLE, Unit.DEG, 180.0 / math.pi),
    Unit.S: (Dimension.TIME, Unit.S, 1.0),
    Unit.MS: (Dimension.TIME, Unit.S, 1e-3),
    Unit.MIN: (Dimension.TIME, Unit.S, 60.0),
    Unit.H: (Dimension.TIME, Unit.S, 3600.0),
    Unit.KG: (Dimension.MASS, Unit.KG, 1.0),
    Unit.G: (Dimension.MASS, Unit.KG, 1e-3),
    Unit.T: (Dimension.MASS, Unit.KG, 1000.0),
    Unit.HZ: (Dimension.FREQUENCY, Unit.HZ, 1.0),
    Unit.KHZ: (Dimension.FREQUENCY, Unit.HZ, 1e3),
    Unit.MHZ: (Dimension.FREQUENCY, Unit.HZ, 1e6),
    Unit.KG_PER_M3: (Dimension.DENSITY, Unit.KG_PER_M3, 1.0),
    Unit.G_PER_CM3: (Dimension.DENSITY, Unit.KG_PER_M3, 1000.0),
    Unit.N_PER_MM: (Dimension.STIFFNESS, Unit.N_PER_MM, 1.0),
    Unit.N_PER_M: (Dimension.STIFFNESS, Unit.N_PER_MM, 1e-3),
}

_UNIT_DIMENSIONS: Final[dict[Unit, frozenset[Dimension]]] = {
    unit: frozenset({definition[0]}) for unit, definition in _UNIT_DEFINITIONS.items()
}
_UNIT_DIMENSIONS[Unit.N_MM] = frozenset({Dimension.MOMENT, Dimension.ENERGY})
_UNIT_DIMENSIONS[Unit.N_M] = frozenset({Dimension.MOMENT, Dimension.ENERGY})


def _validated_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError("quantity value must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise NonFiniteNumberError("quantity value must be finite")
    return number


@dataclass(frozen=True, slots=True)
class CanonicalQuantity:
    """A quantity already expressed in the declared internal unit system."""

    __canonical_namespace__: ClassVar[str] = "piginot.contracts"

    value: float
    unit: Unit
    dimension: Dimension | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _validated_number(self.value))
        if not isinstance(self.unit, Unit):
            raise ContractValidationError("canonical quantity unit must be a Unit")
        if not self.unit.is_canonical:
            raise ContractValidationError(
                f"{self.unit.value!r} is not a canonical internal unit"
            )
        dimension = self.unit.dimension if self.dimension is None else self.dimension
        if not isinstance(dimension, Dimension):
            raise ContractValidationError(
                "canonical quantity dimension must be a Dimension"
            )
        if dimension not in _UNIT_DIMENSIONS[self.unit]:
            raise UnitMismatchError(
                f"{self.unit.value!r} cannot represent {dimension.value}"
            )
        object.__setattr__(self, "dimension", dimension)


@dataclass(frozen=True, slots=True)
class Quantity:
    """A DTO-boundary quantity whose source unit remains explicit."""

    __canonical_namespace__: ClassVar[str] = "piginot.contracts"

    value: float
    unit: Unit
    dimension: Dimension | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _validated_number(self.value))
        if not isinstance(self.unit, Unit):
            raise ContractValidationError("quantity unit must be a Unit")
        dimension = self.unit.dimension if self.dimension is None else self.dimension
        if not isinstance(dimension, Dimension):
            raise ContractValidationError("quantity dimension must be a Dimension")
        if dimension not in _UNIT_DIMENSIONS[self.unit]:
            raise UnitMismatchError(
                f"{self.unit.value!r} cannot represent {dimension.value}"
            )
        object.__setattr__(self, "dimension", dimension)

    def to_unit(self, target: Unit) -> float:
        """This quantity's value in ``target``, a unit of the same dimension."""
        return convert(self.value, self.unit, target)

    def to_canonical(
        self, *, expected_dimension: Dimension | None = None
    ) -> CanonicalQuantity:
        return to_canonical(self, expected_dimension=expected_dimension)


def convert(value: float, source: Unit, target: Unit) -> float:
    """``value`` in ``source`` expressed in ``target``; both must share a dimension."""
    shared = _UNIT_DIMENSIONS[source] & _UNIT_DIMENSIONS[target]
    if not shared:
        raise UnitMismatchError(
            f"cannot convert {source.value!r} "
            f"({', '.join(sorted(d.value for d in _UNIT_DIMENSIONS[source]))}) to "
            f"{target.value!r} "
            f"({', '.join(sorted(d.value for d in _UNIT_DIMENSIONS[target]))})"
        )
    number = _validated_number(value)
    if source is target:
        return number
    factor = Decimal(str(source.canonical_factor)) / Decimal(
        str(target.canonical_factor)
    )
    return float(Decimal(str(number)) * factor)


def to_canonical(
    value: object, *, expected_dimension: Dimension | None = None
) -> CanonicalQuantity:
    """Explicitly cross the DTO boundary into the internal unit system."""

    if not isinstance(value, Quantity):
        raise BareDimensionalValueError(
            "dimensional values require an explicit Quantity and unit"
        )
    actual_dimension = value.dimension
    if not isinstance(actual_dimension, Dimension):
        raise ContractValidationError("quantity dimension is unresolved")
    if expected_dimension is not None and actual_dimension is not expected_dimension:
        raise UnitMismatchError(
            f"expected {expected_dimension.value}, got {actual_dimension.value}"
        )
    converted = Decimal(str(value.value)) * Decimal(str(value.unit.canonical_factor))
    return CanonicalQuantity(
        value=float(converted),
        unit=value.unit.canonical_unit,
        dimension=actual_dimension,
    )
