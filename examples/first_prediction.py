"""Ask a shipped model twice: inside the range it was checked on, and outside it.

Needs only ``pip install -e ".[runtime]"``. Run it from the repository root::

    python -m examples.first_prediction

It calls ``formamech predict`` for the notched plate that ships in ``bundles/``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from formamech.cli import main as formamech

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundles" / "notched-v1-cp-freeze"
REQUESTS = ("notched-in-domain", "notched-out-of-envelope")


def ask(name: str, folder: Path) -> str:
    request = ROOT / "bundles" / "requests" / f"{name}.json"
    output = folder / f"{name}.json"
    code = formamech(
        ["predict", str(BUNDLE), "--request", str(request), "--bounds"]
        + ["--output", str(output)]
    )
    if code not in (0, 2):  # 2 is a refusal; anything else was already explained
        raise SystemExit(code)
    inputs = json.loads(request.read_text(encoding="utf-8"))["inputs"]
    strain = inputs["nominal_axial_strain"]["value"]
    answer: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
    return describe(strain, answer)


def describe(strain: float, answer: dict[str, Any]) -> str:
    prediction = answer.get("prediction", answer)
    head = f"notched plate stretched to strain {strain:.2f}"
    if prediction["verdict"] == "REFUSED":
        reasons = ", ".join(prediction["reason_codes"])
        return f"{head}: refused ({reasons}), no numbers returned"
    peak = prediction["qois"][0]
    bounds = answer["bounds"]["upper_bounds"]
    return "\n".join(
        [
            f"{head}: answered",
            f"  peak stress   {peak['value']:.0f} {peak['unit']}",
            f"  error bound   peak {bounds['absolute_peak_error']:.1%}, "
            f"displacement {bounds['u_relative_l2']:.1%} "
            "(for at least 90 % of requests like the test cases)",
            f"  claim level   {prediction['claim_level']}",
        ]
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        for name in REQUESTS:
            print(ask(name, Path(folder)))


if __name__ == "__main__":
    main()
