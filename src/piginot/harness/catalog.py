"""Built-in FormaMech capability catalog orchestrator for AI agents (W0.4).

Delegates capability registration to modular domain registrars under
:mod:`piginot.harness.domains` so each engineering vertical evolves cleanly
behind a single strongly-typed, sandboxed, budget-governed registry.
"""

from __future__ import annotations

from piginot.harness.artifacts import apply_builtin_artifact_io
from piginot.harness.domains import DOMAIN_REGISTRARS, register_all_domains
from piginot.harness.registry import CapabilityRegistry


def build_default_registry() -> CapabilityRegistry:
    """Build and return the full default FormaMech capability registry."""
    reg = CapabilityRegistry()
    register_all_domains(reg)
    apply_builtin_artifact_io(reg)
    return reg


__all__ = ("DOMAIN_REGISTRARS", "build_default_registry")
