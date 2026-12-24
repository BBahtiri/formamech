"""How an answer with an error band is reported, whichever model it comes from."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from piginot.bounds.rechecks import BandChecks
    from piginot.harness.session import HarnessContext
    from piginot.serving.part_answers_3d import Check

AnsweredBy = Literal["model", "solver", "nobody"]

#: Why bands are not used any more. Follows "It was solved because".
BANDS_BROKEN: Final = (
    "later solves were outside of the error bands more often than the bands allow"
)
CHECKS_CHANGED: Final = (
    "the later checks of the error bands are not the ones that the ledger recorded"
)

#: Resolved argument with the counts of a call that checked bands.
BAND_CHECKS: Final = "band_checks"


def checks_in_ledger(entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The last counts that the ledger holds for each set of bands, oldest bands first."""
    last: dict[str, dict[str, Any]] = {}
    for entry in entries:
        found = (entry.get("resolved_arguments") or {}).get(BAND_CHECKS)
        if entry.get("ok") and isinstance(found, Mapping):
            last[str(found["bands_sha256"])] = {
                **found,
                "entry": entry["index"],
                "timestamp_utc": entry["timestamp_utc"],
                "bands_of": entry["arguments"].get("bands_of", "other_loads"),
            }
    return list(last.values())


#: What reading checks that were changed by hand can raise.
_UNREADABLE: Final = (ValueError, KeyError, TypeError, AttributeError)


def later_checks(
    ctx: HarnessContext, folder: Path, bands_sha256: str
) -> tuple[BandChecks | None, str]:
    """What solves after these bands were measured say about them, if any were made.

    With the reason why the bands cannot be used, which is empty when they can.
    """
    from piginot.bounds.rechecks import BandChecks

    try:
        kept = BandChecks.load(folder)
    except _UNREADABLE:
        return None, CHECKS_CHANGED
    if kept is not None and kept.bands_sha256 != bands_sha256:
        kept = None
    last = next(
        (
            c
            for c in checks_in_ledger(ctx.harness.read_ledger())
            if c["bands_sha256"] == bands_sha256
        ),
        None,
    )
    if last is not None:
        # A call that was cut off has kept more cases than the ledger knows of.
        known = sum(last["checked"].values())
        if kept is None or kept.first(known).sha256 != last["sha256"]:
            return None, CHECKS_CHANGED
    return kept, BANDS_BROKEN if kept is not None and kept.broken else ""


def clear_unreadable_checks(folder: Path) -> None:
    """Remove checks that were changed by hand, once the bands are measured anew.

    Nothing could be added to them. What they counted stays in the ledger, where bands that
    are the same as before are still held against it.
    """
    from piginot.bounds.rechecks import BAND_CHECKS_FILE, BandChecks

    try:
        BandChecks.load(folder)
    except _UNREADABLE:
        (folder / BAND_CHECKS_FILE).unlink()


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


__all__ = (
    "BANDS_BROKEN",
    "BAND_CHECKS",
    "CHECKS_CHANGED",
    "AnsweredBy",
    "checks_in_ledger",
    "clear_unreadable_checks",
    "estimates",
    "later_checks",
    "percent",
    "trust_receipt",
)
