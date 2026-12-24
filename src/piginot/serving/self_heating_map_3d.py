"""How warm a part gets under repeated load, for any amplitude and pace, without a solve.

A cyclic self-heating run (:mod:`piginot.fem.self_heating_3d`) follows every load cycle and
takes minutes. For one part and one material its result depends on two numbers only, how far
the part is stretched and how often, and it does so smoothly, so a few runs describe all of
them. The map is learned from the logarithms, because heat grows about with the square of
the stretch and over several orders of magnitude with the pace.

It is trusted as the answers about loads are (:mod:`piginot.serving.part_answers_3d`): the
error bands come from runs the map had not seen, and an answer counts only for the same
part, inside the range that was learned, when its heat adds up about as well as the bands and
the test runs allow, and when the bands are narrow enough. Anything else is for the solver.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.conformal import confident_bound
from piginot.contracts import canonical_json_bytes
from piginot.fem.self_heating_3d import CyclicSelfHeatingResult
from piginot.serving.field_regression import FieldRegression
from piginot.serving.part_answers_3d import Check

FloatArray = NDArray[np.float64]

HEATING_MAP_SCHEMA: Final = "formamech.self-heating-map-3d-v1"
MAP_FILE: Final = "heating_map.json"
_WEIGHTS: Final = "heating_map.npz"

#: What is said about a run, and in which unit.
HEATING_QUANTITIES: Final[Mapping[str, str]] = {
    "peak_temperature_rise_k": "K",
    "total_dissipation_mj": "mJ",
    "adiabatic_rise_per_cycle_k_max": "K",
}
#: Below this share of the hottest point, how warm a point is makes no difference.
_COOL: Final = 1.0e-6
#: This far past the ends of the range, a load still belongs to it (rounding only).
_EDGE: Final = 1.0e-9


@dataclass(frozen=True, slots=True)
class HeatingRange:
    """The amplitudes and paces that a map holds for."""

    strain_from: float = 0.01
    strain_to: float = 0.1
    frequency_from_hz: float = 0.1
    frequency_to_hz: float = 10.0

    def __post_init__(self) -> None:
        for low, high, name in (
            (self.strain_from, self.strain_to, "strain"),
            (self.frequency_from_hz, self.frequency_to_hz, "frequency"),
        ):
            if not (math.isfinite(high) and 0.0 < low < high):
                raise ValueError(
                    f"the {name} range must go from a number above 0 to a larger one"
                )

    @property
    def _ends(self) -> FloatArray:
        return np.log(
            [
                [self.strain_from, self.frequency_from_hz],
                [self.strain_to, self.frequency_to_hz],
            ]
        )

    def place_of(self, peak_strain: float, frequency_hz: float) -> FloatArray:
        """Where a load is in the range, each number from 0 to 1."""
        low, high = self._ends
        return np.asarray((np.log([peak_strain, frequency_hz]) - low) / (high - low))

    def load_at(self, place: FloatArray) -> tuple[float, float]:
        """Peak strain and frequency at a place."""
        low, high = self._ends
        strain, frequency = np.exp(low + np.asarray(place) * (high - low))
        return float(strain), float(frequency)

    def beyond(self, peak_strain: float, frequency_hz: float) -> list[str]:
        """What about a load is outside of the range."""
        place = self.place_of(peak_strain, frequency_hz)
        return [
            name
            for name, p in zip(("peak strain", "frequency"), place, strict=True)
            if not -_EDGE <= p <= 1.0 + _EDGE
        ]


@dataclass(frozen=True, slots=True, eq=False)
class HeatingRun:
    """What the map learns from one run, and what it says about one."""

    quantities: Mapping[str, float]
    #: Share of the released heat that has left the part by the end of the run.
    loss_share: float
    nodal_rise_k: FloatArray

    @classmethod
    def of(cls, result: CyclicSelfHeatingResult) -> HeatingRun:
        heat = result.heat_balance
        return cls(
            quantities={
                "peak_temperature_rise_k": result.peak_temperature_rise_k,
                "total_dissipation_mj": float(np.sum(result.step_dissipation_mj)),
                "adiabatic_rise_per_cycle_k_max": result.adiabatic_rise_per_cycle_k_max,
            },
            loss_share=heat.convective_loss_j / max(heat.heat_released_j, 1.0e-300),
            nodal_rise_k=result.nodal_temperature_k - result.initial_temperature_k,
        )

    def to_array(self) -> FloatArray:
        return np.concatenate(
            (list(self.quantities.values()), [self.loss_share], self.nodal_rise_k)
        )

    @classmethod
    def from_array(cls, values: FloatArray) -> HeatingRun:
        n = len(HEATING_QUANTITIES)
        return cls(
            dict(zip(HEATING_QUANTITIES, map(float, values[:n]), strict=True)),
            float(values[n]),
            np.asarray(values[n + 1 :]),
        )


@dataclass(frozen=True, slots=True, eq=False)
class HeatingAnswer:
    """What the map says about one load, and whether that can be trusted."""

    checks: tuple[Check, ...]
    run: HeatingRun | None

    @property
    def trusted(self) -> bool:
        return self.run is not None and all(c.passed for c in self.checks)

    @property
    def doubts(self) -> tuple[str, ...]:
        return tuple(c.because for c in self.checks if not c.passed)


@dataclass(frozen=True, slots=True, eq=False)
class SelfHeatingMap3D:
    """Peak temperature, heat and temperature field over peak strain and frequency."""

    mesh_id: str
    #: Arguments of the run that is described, all but peak strain and frequency.
    setup: Mapping[str, Any]
    within: HeatingRange
    heat_fraction: float
    #: Heat that warms each node by one kelvin (J/K).
    node_capacity_j_per_k: FloatArray
    numbers: FieldRegression
    field: FieldRegression
    learned_runs: int
    #: Set by :meth:`tested`.
    coverage: float = 0.0
    confidence: float = 0.0
    share_of_part: float = 0.0
    test_runs: int = 0
    quantities: Mapping[str, float] = dataclasses.field(default_factory=dict)
    field_band: float = math.inf
    out_of_balance: float = 0.0

    @classmethod
    def learn(
        cls,
        mesh_id: str,
        setup: Mapping[str, Any],
        within: HeatingRange,
        places: FloatArray,
        runs: Sequence[HeatingRun],
        *,
        heat_fraction: float,
        node_capacity_j_per_k: FloatArray,
    ) -> SelfHeatingMap3D:
        x = 2.0 * np.asarray(places) - 1.0
        numbers = [
            [*(math.log(max(v, 1.0e-300)) for v in r.quantities.values()), r.loss_share]
            for r in runs
        ]
        warm = [
            np.log(np.maximum(r.nodal_rise_k, _COOL * float(np.max(r.nodal_rise_k))))
            for r in runs
        ]
        return cls(
            mesh_id=mesh_id,
            setup=dict(setup),
            within=within,
            heat_fraction=float(heat_fraction),
            node_capacity_j_per_k=np.asarray(node_capacity_j_per_k),
            numbers=FieldRegression.fit(x, np.asarray(numbers)),
            field=FieldRegression.fit(x, np.stack(warm)),
            learned_runs=len(runs),
        )

    def predict(self, peak_strain: float, frequency_hz: float) -> HeatingRun:
        """What the map says, trusted or not."""
        x = 2.0 * self.within.place_of(peak_strain, frequency_hz) - 1.0
        *logs, loss = self.numbers(x)
        return HeatingRun(
            dict(zip(HEATING_QUANTITIES, map(math.exp, logs), strict=True)),
            float(loss),
            np.exp(self.field(x)),
        )

    def out_of_balance_of(self, run: HeatingRun) -> float:
        """Heat that is unaccounted for in a prediction, as a share of what was released.

        The heat, what the part still holds of it and what it has given off are predicted
        one by one, so nothing but a good prediction makes them add up.
        """
        released = 1.0e-3 * run.quantities["total_dissipation_mj"] * self.heat_fraction
        held = float(self.node_capacity_j_per_k @ run.nodal_rise_k)
        return abs(1.0 - run.loss_share - held / max(released, 1.0e-300))

    def tested(
        self,
        runs: Sequence[tuple[float, float, HeatingRun]],
        *,
        coverage: float = 0.9,
        confidence: float = 0.95,
        share_of_part: float = 0.95,
    ) -> tuple[SelfHeatingMap3D, list[dict[str, float]]]:
        """Compare with runs it has not seen (strain, frequency, run): bands and gaps."""
        if not 0.5 <= share_of_part <= 1.0:
            raise ValueError("share_of_part must be from 0.5 to 1")
        gaps = [
            {
                "peak_strain": strain,
                "frequency_hz": frequency,
                **self._off_by(strain, frequency, run, share_of_part),
            }
            for strain, frequency, run in runs
        ]

        def band(name: str) -> float:
            return confident_bound(
                [g[name] for g in gaps], 1.0 - coverage, confidence
            ).bound

        return (
            dataclasses.replace(
                self,
                coverage=float(coverage),
                confidence=float(confidence),
                share_of_part=float(share_of_part),
                test_runs=len(gaps),
                quantities={name: band(name) for name in HEATING_QUANTITIES},
                field_band=band("nodal_rise_k"),
                out_of_balance=max(g["out_of_balance"] for g in gaps),
            ),
            gaps,
        )

    def _off_by(
        self, strain: float, frequency: float, run: HeatingRun, share: float
    ) -> dict[str, float]:
        """How far the map is from one run, relative to what the map says."""
        said = self.predict(strain, frequency)
        off = np.abs(said.nodal_rise_k - run.nodal_rise_k)
        return {
            **{k: abs(run.quantities[k] - v) / v for k, v in said.quantities.items()},
            "nodal_rise_k": float(
                np.quantile(off, share, method="higher") / np.max(said.nodal_rise_k)
            ),
            "out_of_balance": self.out_of_balance_of(said),
        }

    @property
    def widest(self) -> float:
        return max(self.quantities.values(), default=math.inf)

    @property
    def half_widths(self) -> dict[str, float]:
        """Every band, by the name of its gap in :meth:`tested`."""
        return {**self.quantities, "nodal_rise_k": self.field_band}

    def gaps(
        self, peak_strain: float, frequency_hz: float, run: HeatingRun
    ) -> dict[str, float]:
        """How far the map is from a later run, counted as when the bands were measured."""
        gaps = self._off_by(peak_strain, frequency_hz, run, self.share_of_part)
        return {name: gaps[name] for name in self.half_widths}

    def answer(
        self, mesh_id: str, peak_strain: float, frequency_hz: float, *, tolerance: float
    ) -> HeatingAnswer:
        """What the map says, with every check. ``tolerance`` is the widest band allowed."""
        if mesh_id != self.mesh_id:
            changed = Check(
                "same_part", False, "the mesh of the part has changed since the map"
            )
            return HeatingAnswer((changed,), None)
        beyond = self.within.beyond(peak_strain, frequency_hz)
        if beyond:
            # Nothing it says there means anything, so nothing else is looked at.
            out = Check(
                "range",
                False,
                f"the {' and the '.join(beyond)} {'are' if len(beyond) > 1 else 'is'} "
                "outside of what the map was made for",
            )
            return HeatingAnswer((Check("same_part", True), out), None)
        run = self.predict(peak_strain, frequency_hz)
        # A gap smaller than the band is no sign that the band does not hold.
        limit = max(self.out_of_balance, self.widest)
        off = self.out_of_balance_of(run)
        balanced, narrow = off <= limit, self.widest <= tolerance
        return HeatingAnswer(
            (
                Check("same_part", True),
                Check("range", True),
                Check(
                    "balance",
                    balanced,
                    ""
                    if balanced
                    else "the predicted heat is further from adding up than the error band and "
                    "the test runs allow",
                    off,
                    limit,
                ),
                Check(
                    "tolerance",
                    narrow,
                    ""
                    if narrow
                    else f"the error band of ±{self.widest:.2g} is wider than the "
                    f"±{tolerance:.2g} asked for",
                    self.widest,
                    tolerance,
                ),
            ),
            run,
        )

    def largest_strain(
        self, frequency_hz: float, allowed_rise_k: float
    ) -> float | None:
        """Up to where the part stays below ``allowed_rise_k``, at the top of the band.

        ``None``: nowhere in the range. The end of the range when it always does.
        """

        def rise(strain: float) -> float:
            peak = self.predict(strain, frequency_hz).quantities[
                "peak_temperature_rise_k"
            ]
            return peak * (1.0 + self.quantities["peak_temperature_rise_k"])

        low, high = self.within.strain_from, self.within.strain_to
        if rise(low) > allowed_rise_k:
            return None
        if rise(high) <= allowed_rise_k:
            return high
        while high - low > 1.0e-4 * high:
            middle = math.sqrt(low * high)
            low, high = (
                (middle, high) if rise(middle) <= allowed_rise_k else (low, middle)
            )
        return low

    def grid(self, strains: int = 5, frequencies: int = 25) -> dict[str, Any]:
        """Peak temperature rise over the whole range, for a chart."""
        r = self.within
        amount = np.geomspace(r.strain_from, r.strain_to, strains)
        pace = np.geomspace(r.frequency_from_hz, r.frequency_to_hz, frequencies)
        return {
            "peak_strain": [float(v) for v in amount],
            "frequency_hz": [float(v) for v in pace],
            "peak_temperature_rise_k": [
                [
                    self.predict(float(e), float(f)).quantities[
                        "peak_temperature_rise_k"
                    ]
                    for f in pace
                ]
                for e in amount
            ],
        }

    # -- keeping it --------------------------------------------------------------------------

    def _arrays(self) -> dict[str, FloatArray]:
        return {
            "node_capacity_j_per_k": self.node_capacity_j_per_k,
            **{f"numbers_{k}": v for k, v in self.numbers.arrays().items()},
            **{f"field_{k}": v for k, v in self.field.arrays().items()},
        }

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": HEATING_MAP_SCHEMA,
            **{k: getattr(self, k) for k in _PLAIN},
            "setup": dict(self.setup),
            "quantities": dict(self.quantities),
            "within": dataclasses.asdict(self.within),
            "weights_sha256": _digest(self._arrays()),
        }
        return {**doc, "map_sha256": _sha256(doc)}

    @property
    def sha256(self) -> str:
        return str(self.document()["map_sha256"])

    def save(self, folder: Path) -> tuple[Path, Path]:
        """Write the map. The path of its description and that of its numbers."""
        folder.mkdir(parents=True, exist_ok=True)
        about, weights = folder / MAP_FILE, folder / _WEIGHTS
        # numpy adds the ending when it is missing.
        fresh = folder / f".fresh-{_WEIGHTS}"
        np.savez(fresh, **self._arrays())  # type: ignore[arg-type]
        os.replace(fresh, weights)
        text = json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
        about.write_text(text + "\n", encoding="utf-8")
        return about, weights

    @classmethod
    def load(cls, folder: Path) -> SelfHeatingMap3D | None:
        """The map kept in ``folder``, or ``None``. Refused when it was changed."""
        about, weights = folder / MAP_FILE, folder / _WEIGHTS
        if not about.is_file() or not weights.is_file():
            return None
        doc = json.loads(about.read_text(encoding="utf-8"))
        if doc.get("schema") != HEATING_MAP_SCHEMA:
            raise ValueError(f"{about.name} is no heating map of this version")
        with np.load(weights, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k], np.float64) for k in data.files}

        def part(prefix: str) -> FieldRegression:
            return FieldRegression.from_arrays(
                {
                    k.removeprefix(prefix): v
                    for k, v in arrays.items()
                    if k.startswith(prefix)
                }
            )

        kept = cls(
            **{k: doc[k] for k in _PLAIN},
            setup=doc["setup"],
            quantities=doc["quantities"],
            within=HeatingRange(**doc["within"]),
            node_capacity_j_per_k=arrays["node_capacity_j_per_k"],
            numbers=part("numbers_"),
            field=part("field_"),
        )
        if kept.sha256 != doc.get("map_sha256"):
            raise ValueError("the heating map does not have the hash it gives")
        return kept


#: Fields that are one number or one word.
_PLAIN: Final = (
    "mesh_id",
    "heat_fraction",
    "learned_runs",
    "coverage",
    "confidence",
    "share_of_part",
    "test_runs",
    "field_band",
    "out_of_balance",
)


def _sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(doc))).hexdigest()


def _digest(arrays: Mapping[str, FloatArray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name], np.float64)
        h.update(f"{name}{values.shape}".encode())
        h.update(values.tobytes())
    return h.hexdigest()


__all__ = (
    "HEATING_MAP_SCHEMA",
    "HEATING_QUANTITIES",
    "MAP_FILE",
    "HeatingAnswer",
    "HeatingRange",
    "HeatingRun",
    "SelfHeatingMap3D",
)
