"""Capabilities registered by tests, as a plugin would."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from piginot.harness.artifacts import ArtifactNeed, ArtifactOutput
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry


def register_capability(
    reg: CapabilityRegistry,
    name: str,
    handler: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]],
    *,
    needs: tuple[ArtifactNeed, ...] | None = None,
    produces: tuple[ArtifactOutput, ...] | None = None,
) -> str:
    reg.register(
        CapabilitySpec(
            name=name,
            domain=CapabilityDomain.DISCOVER,
            summary="Test capability.",
            description="Test capability.",
            input_schema={"type": "object", "properties": {}},
            cost_class=CostClass.ZERO_SOLVE,
            needs=needs,
            produces=produces,
        ),
        handler,
    )
    return name


def register_undeclared(reg: CapabilityRegistry) -> str:
    """A capability that does not say which files it reads."""
    return register_capability(reg, "discover.plugin", lambda ctx, args: {"ran": True})
