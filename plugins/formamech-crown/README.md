# `formamech-crown` — Optional Reduced-Basis IBP / CROWN Verifier Plugin (ADR-205)

Propagates mathematically sound **Interval Bound Propagation (IBP)** and
**linear-relaxation CROWN** bounds continuously across parametric CAD envelopes
$\theta \in [\theta_L, \theta_U]$ for compact reduced-basis (POD / spectral)
surrogate heads, paired with Gauss–Legendre quadrature mean certification.

Per **ADR-205**, this plugin is strictly decoupled from core cross-attention
transformers (`PhysicsSliceAttention` / `CantoNurbsEnergyOperator`) and refuses
unsupported attention architectures fail-closed, abstaining cleanly
(`ABSTAIN_VACUOUS`) whenever certified bound widths exceed caller tolerances.
