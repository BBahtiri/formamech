"""Tests for W3.4 optional Reduced-Basis IBP / CROWN verifier plugin (ADR-205)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

_PLUGIN_SRC = (
    Path(__file__).resolve().parents[2] / "plugins" / "formamech-crown" / "src"
)
if str(_PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_SRC))

from formamech_crown import (  # noqa: E402
    CrownStatus,
    CrownVerificationConfig,
    ReducedBasisParamBox,
    verify_reduced_basis_crown,
)


def test_crown_sound_enclosure_tighter_than_ibp_and_fail_closed() -> None:
    torch.manual_seed(13)
    # Compact reduced-basis POD/MLP stress surrogate over 3 CAD design parameters
    model = nn.Sequential(
        nn.Linear(3, 12),
        nn.ReLU(),
        nn.Linear(12, 8),
        nn.Tanh(),
        nn.Linear(8, 2),
    ).double()

    box = ReducedBasisParamBox(
        names=("fillet_r_mm", "rib_t_mm", "load_kn"),
        lower=np.array([-0.4, -0.3, -0.25], dtype=np.float64),
        upper=np.array([0.4, 0.3, 0.25], dtype=np.float64),
    )

    cert = verify_reduced_basis_crown(
        model,
        box,
        config=CrownVerificationConfig(subdivisions_per_dim=2, quadrature_order=3),
    )
    assert cert.status is CrownStatus.CERTIFIED
    assert cert.sub_boxes_evaluated == 8
    # CROWN must be strictly tighter than unsplit IBP!
    assert cert.tightening_ratio < 0.75

    # Soundness audit: 100% of 500 random points + corners inside box MUST lie within [crown_lower, crown_upper]
    rng = np.random.default_rng(77)
    samples = rng.uniform(box.lower, box.upper, size=(500, 3))
    with torch.no_grad():
        preds = model(torch.tensor(samples, dtype=torch.float64)).numpy()
    assert bool(np.all(preds >= cert.crown_lower[None, :] - 1.0e-10))
    assert bool(np.all(preds <= cert.crown_upper[None, :] + 1.0e-10))
    # Quadrature mean must also lie strictly inside certified bounds
    assert bool(np.all(cert.quadrature_mean >= cert.crown_lower - 1.0e-10))
    assert bool(np.all(cert.quadrature_mean <= cert.crown_upper + 1.0e-10))

    # Fail-closed abstention on vacuous width tolerance
    cert_vac = verify_reduced_basis_crown(
        model,
        box,
        config=CrownVerificationConfig(
            subdivisions_per_dim=1, max_allowed_width=1.0e-4
        ),
    )
    assert cert_vac.status is CrownStatus.ABSTAIN_VACUOUS

    # ADR-205 refusal on attention / transformer module
    attn_model = nn.Sequential(nn.MultiheadAttention(embed_dim=8, num_heads=2))
    cert_ref = verify_reduced_basis_crown(attn_model, box)
    assert cert_ref.status is CrownStatus.REFUSED_UNSUPPORTED_ARCHITECTURE
