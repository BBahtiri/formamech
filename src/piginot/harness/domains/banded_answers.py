"""How an answer with an error band is reported, whichever model it comes from."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from piginot.serving.part_answers_3d import Check

AnsweredBy = Literal["model", "solver", "nobody"]


def estimates(
    values: Mapping[str, float],
    units: Mapping[str, str],
    half_widths: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    """Each value with the ends of its band and its unit. No half width: an exact solve."""
    return {
        name: {
            "value": value,
            "lower": value * (1.0 - half_widths.get(name, 0.0)),
            "upper": value * (1.0 + half_widths.get(name, 0.0)),
            "unit": units[name],
        }
        for name, value in values.items()
    }


def percent(share: float) -> str:
    return f"{100.0 * share:.2g} %"


def trust_receipt(
    by: AnsweredBy,
    *,
    mode: str,
    model: str,
    model_sha256: str | None,
    mesh_id: str,
    request_hash: str | None,
    admissibility: Mapping[str, Any] | None,
    bands: Mapping[str, Any] | None,
    checks: Sequence[Check],
    solved: Mapping[str, Any] | None,
    doubts: Sequence[str],
) -> dict[str, Any]:
    """The same receipt that a prediction of a parametric surrogate carries.

    ``bands``: ``coverage``, ``confidence``, ``share_of_part`` and what else is worth
    keeping about them, or ``None`` when no model was asked.
    """
    from piginot.certify.receipt import (
        ArtifactDigests,
        TrustReceipt,
        VerificationTier,
    )

    conformal = None
    if bands is not None:
        rest = {
            k: v for k, v in bands.items() if k not in ("coverage", "share_of_part")
        }
        conformal = {
            "refused": by != "model",
            "statement": "surrogate_within_conformal_bound" if by == "model" else None,
            "alpha": 1.0 - bands["coverage"],
            "gamma": 1.0 - bands["share_of_part"],
            **rest,
            "checks": [c.document() for c in checks],
        }
    return TrustReceipt(
        mode=mode,
        serving_path={"model": model, "solver": "fem", "nobody": "refused"}[by],
        claim_level="NOT_VERIFIED",
        verification_tier={
            "model": VerificationTier.CONFORMAL_BOUNDED,
            "solver": VerificationTier.DISCRETE_FEM_VERIFIED,
            "nobody": VerificationTier.REFUSED,
        }[by],
        artifact_digests=ArtifactDigests(
            weights_sha256=model_sha256, mesh_id=mesh_id, request_hash=request_hash
        ),
        tier0_admissibility=None if admissibility is None else dict(admissibility),
        tier1_conformal=conformal,
        tier2_fem=None if solved is None else dict(solved),
        reason="; ".join(doubts) or "within the error bands",
    ).document()


__all__ = ("AnsweredBy", "estimates", "percent", "trust_receipt")
