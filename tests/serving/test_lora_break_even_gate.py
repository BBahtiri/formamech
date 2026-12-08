"""Break-even gate on Tier 1.5 test-time LoRA (Run #2 Feature 1)."""

from __future__ import annotations

from typing import Any, cast

from piginot.serving.test_time_lora import (
    TestTimeLoraStatus,
    adapt_operator_at_test_time,
    adapt_surface_operator_3d_at_test_time,
)
from piginot.verification.amortization import (
    ReuseCosts,
    RevisionKind,
    reuse_decision,
)


def _fem_cheaper() -> Any:
    return reuse_decision(
        ReuseCosts(
            fem_seconds=1.0,
            inference_seconds=0.01,
            lora_adapt_seconds=3.0,
            retrain_seconds=900.0,
        ),
        revision=RevisionKind.PARAMETER_SHIFT,
        expected_queries=4,
    )


def test_2d_lora_skipped_when_break_even_not_met() -> None:
    sentinel = object()
    op, report = adapt_operator_at_test_time(
        cast(Any, sentinel),
        domain=cast(Any, None),
        parameters=cast(Any, None),
        frame=cast(Any, None),
        lifting=cast(Any, None),
        material=cast(Any, None),
        reuse=_fem_cheaper(),
    )
    assert op is sentinel
    assert report.status is TestTimeLoraStatus.ROLLED_BACK
    assert report.steps_taken == 0
    assert report.halt_reason == "break_even_not_met:fem_only"


def test_3d_lora_skipped_when_break_even_not_met() -> None:
    sentinel = object()
    op, report = adapt_surface_operator_3d_at_test_time(
        cast(Any, sentinel),
        mesh=cast(Any, None),
        material=cast(Any, None),
        clamped_face_tags=(),
        loaded_face_tags=(),
        lifting=cast(Any, None),
        parameter_vector=(),
        reuse=_fem_cheaper(),
    )
    assert op is sentinel
    assert report.rolled_back
    assert report.document()["halt_reason"].startswith("break_even_not_met")
