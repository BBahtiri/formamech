"""Modular domain capability registrars for the FormaMech AI-Agent Harness (W0.4)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

from piginot.harness.domains import (
    cad,
    decision,
    discover,
    elastomer,
    fem_multiphysics,
    part_analysis,
    production_v5,
    robotics,
    snap_femu_trust,
    spine_v2,
    surrogate_governance,
)
from piginot.harness.registry import CapabilityRegistry

DomainRegistrar = Callable[[CapabilityRegistry], None]

DOMAIN_REGISTRARS: Final[tuple[tuple[str, DomainRegistrar], ...]] = (
    ("discover", discover.register_capabilities),
    ("cad", cad.register_capabilities),
    ("fem_multiphysics", fem_multiphysics.register_capabilities),
    ("part_analysis", part_analysis.register_capabilities),
    ("surrogate_governance", surrogate_governance.register_capabilities),
    ("production_v5", production_v5.register_capabilities),
    ("robotics", robotics.register_capabilities),
    ("snap_femu_trust", snap_femu_trust.register_capabilities),
    ("spine_v2", spine_v2.register_capabilities),
    ("elastomer", elastomer.register_capabilities),
    ("decision", decision.register_capabilities),
)


def register_all_domains(reg: CapabilityRegistry) -> None:
    """Register every built-in FormaMech domain capability module into ``reg``."""
    for _, registrar in DOMAIN_REGISTRARS:
        registrar(reg)


__all__ = ("DOMAIN_REGISTRARS", "DomainRegistrar", "register_all_domains")
