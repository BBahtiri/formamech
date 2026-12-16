# Real-World Experimental Validation (ASME V&V 10 & Active Test Reduction)

This page documents FormaMech's end-to-end validation against **real, public, peer-reviewed experimental datasets** spanning electro-thermal battery cycling, 3D laser-printed aerospace superalloys, and finite-strain rubber/polymer digital image correlation (DIC) & tensile testing.

> **Pure-MIT Repository Hygiene:** Raw external dataset files are **never** committed to this repository. All reproduction scripts download and SHA-256 verify upstream files strictly inside the gitignored `.formamech-runs/datasets/` cache. Only pure-MIT reproduction scripts, aggregate metrics, cryptographic receipts, and self-generated plots live in Git.

---

## Executive Summary

| Benchmark | Physical Domain & Source | Physics Simulation Prior | Best Blind Holdout Result | Physical Lab Tests Skipped / Mesh Compression | Key Epistemic / Safety Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Case #1 — Attia et al. (*Nature* 2020)** | **230 real A123 18650 LFP cells** (`185` cycler + `45` true run-to-failure), `CC-BY-4.0` | Frozen 1D electro-thermal Joule ODE + Wang et al. (2011) Arrhenius SEI law (`u_num = 0.93 cyc`) | **97.2%–99.4%** bias cut (`3,730 → 106 cyc`, `R²=0.731`; 45 RTF cells: **`30.0 cyc`, `R²=0.949`**; 224-policy: **`22.5 cyc`, `R²=0.968`**) | **+44% to +81% saved** above replicate noise floor (`6–7` active vs. `11–36` random tests) | **Fail-closed on real batch drift:** Automatically `REJECTED` un-recalibrated calendar-aged validation batch (`E=220.9 > 2·u_val=150.1`); restored `VALIDATED` with 5 calibration protocols |
| **Case #2 — NIST AM-Bench 2022 (`AMB2022-01`)** | **75 mm 3D-printed IN718 bridge** (`2,248` Cornell CHESS synchrotron X-ray voxels + `6` CMM EDM-cut ridges), US Public Domain | **FormaMech track V5-5 3D STEP + finite-strain thermo-mechanical FEM** (`F = F_m F_th`, `4,531` & `8,272` tets, `~3–6 s`) | **EDM warpage:** `r = 0.9996` raw shape; **`20.1 µm`** blind RMSE on 3 ridges (**93.4%** bias cut, **`R²=0.9978`**). **X-ray internal strains (20% scan):** `e_xx` **`459 µε` (`R²=0.856`)**, `e_zz` **`766 µε` (`R²=0.784`)** | **+47% to +72% synchrotron X-ray scans saved** (`50–51` active vs. `111–>130` random scans) | **Actionable engineering finding:** Pure statistical `E ≤ 2·u_val` passed `Anchor → Thin Legs` extrapolation (`R²=0.206`) only via wide GP uncertainty (`±1,695 µε`), highlighting why production gates should pair `E ≤ 2·u_val` with an engineering `max_u_val` cap |
| **Case #3 — Finite-Strain Elastomer & Polymer DIC (`EUCLID` + `Zenodo 10033038` + `Zenodo 18617429`)** | **Real 6-hole SBR rubber FE-DIC** (`1,814` camera nodes, `CC-BY-4.0`) + **18 real polymer tensile coupons** (`CC-BY-4.0`) + **ETH EUCLID** noisy plane-strain plate (`1,441` nodes, eval-only) | **Polyconvex Neural Material (`PANN`) + Adaptive POD/ESCW Hyperreduced FEMU** (zero stress labels in DIC discovery) + **SNAP** + **PI-CP** | **EUCLID hidden stress:** **`3.39%`** (`-81.4%` vs NH `18.17%`), `0.24%` blind reactions. **Real 6-hole SBR blind shear/67% stretch:** **`0.509 mm` (`2.71%` rel-L2)**. **18 real polymer coupons:** **`0.233 MPa` (`R²=0.970`)** | **98.5%–99.2% FEMU mesh reduction** (`22–40` / `2,752` ESCW elements); **SNAP `7 → 3`** Newton steps (`1.5e-13` parity); **PI-CP `33%` tighter** intervals (`0.67×` Split-CP) | **Strict epistemic separation:** Synthetic EUCLID capped at `UNVALIDATED`; physical `ANR 1.2` & `18617429` (`3A`) reach `HOLDOUT_EXPERIMENTALLY_VALIDATED`; cross-batch probe (`3B`, `+0.38 MPa` shift) caught fail-closed (`UNVALIDATED`); `0` bad adversarial SNAP steps |

---

## Case #1 — Closed-Loop Fast-Charging Batteries (Attia et al., *Nature* 2020)

- **Source:** Attia, P. M. et al., *Closed-loop optimization of fast-charging protocols for batteries with machine learning*, *Nature* **578**, 397–402 (2020), `CC-BY-4.0` ([chueh-ermon/battery-fast-charging-optimization](https://github.com/chueh-ermon/battery-fast-charging-optimization)).
- **What was run:** A frozen textbook A123 APR18650M1A electro-thermal ODE + Wang et al. (2011) Arrhenius SEI capacity-fade prior (zero fitting to Attia 2020; `u_num = 0.93 cycles` from `dt = 1.0 s` vs. `0.25 s` grid convergence) paired with FormaMech's V5-2 Kennedy–O'Hagan discrepancy grounding (`ground_simulation_with_experiments`) and Schur-complement GP mutual-information active physical test planner (`run_retrospective_test_reduction_benchmark`).
- **Empirical experimental uncertainty (`u_exp`):** Measured directly from physical cell replicates — single-cell std `124.60 cycles` across 46 replicated cycler protocols, and `109.76 cycles` (`5`-cell mean SEM `49.09 cycles`) across the 45 run-to-failure cells in `fig4_final_results.csv`.

![FormaMech track V5-2 Validation on Attia et al. 2020](assets/validation/attia_2020_vv10_results.png)

### ASME V&V 10 Hybrid Grounding Results (Case #1)

| Study | Cal / Blind Holdout | Prior | Raw Sim RMSE | Grounded RMSE | Bias Cut | Grounded `R²` | `2·u_val` | `E / (2·u_val)` | ASME V&V 10 Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1 — 107 Real Protocols** (185 cells) | 86 / 21 | Wang-2011 ODE | 3,730.0 | **106.0** | **97.2%** | **0.731** | 247.7 | 0.428 | **VALIDATED** |
| **2A — Cross-Batch Calendar-Aging Shift** | 101 early / 9×5 RTF | Wang-2011 ODE | 3,862.2 | 220.9 | 94.3% | -1.386 | 150.1 | 1.471 | **REJECTED** (caught batch drift) |
| **2B-1 — True Run-to-Failure** (45 cells) | 5×5 / 4×5 RTF | Wang-2011 ODE | 3,861.4 | **54.2** | **98.6%** | **0.833** | 152.9 | 0.355 | **VALIDATED** |
| **2B-2 — True Run-to-Failure** (45 cells) | 5×5 / 4×5 RTF | Attia Early-Pred | 146.5 | **30.0** | **79.5%** | **0.949** | 131.7 | 0.228 | **VALIDATED** |
| **3B — Full 224-Policy Matrix** | 179 / 45 | Wang-2011 ODE | 3,721.1 | **22.5** | **99.4%** | **0.968** | 109.7 | 0.205 | **VALIDATED** |

### Active Physical Test-Plan Reduction (10-Seed Random Baseline, 4 Seed Tests)

| Corpus | Target Blind RMSE (cycles) | FormaMech Active Tests | Random Mean Tests (10 seeds) | Physical Tests Saved |
| :--- | ---: | ---: | ---: | ---: |
| **107 Real Cycler Protocols** (`86` pool / `21` blind) | `<= 150` (screening) | **6** | 18.5 | **+67.6%** |
| **107 Real Cycler Protocols** (`86` pool / `21` blind) | `<= 130` (near lab floor) | **6** | 27.2 | **+77.9%** |
| **107 Real Cycler Protocols** (`86` pool / `21` blind) | `<= 120` (at `110`-cyc floor) | **7** | 36.4 | **+80.8%** |
| **107 Real Cycler Protocols** (`86` pool / `21` blind) | `<= 115` (inside noise floor) | 50 | 49.1 | **-1.8%** |
| **Full 224-Policy Matrix** (`179` pool / `45` blind) | `<= 80` (inside `2·u_val`) | **6** | 10.8 | **+44.4%** |
| **Full 224-Policy Matrix** (`179` pool / `45` blind) | `<= 70` (~1.4× 5-cell SEM) | **7** | 12.5 | **+44.0%** |

- **Canonical aggregate summary:** `docs/assets/validation/attia_2020_vv10_summary.json`
- **Reproduce locally:** `python scripts/validate_attia_2020.py`

---

## Case #2 — 3D-Printed IN718 Aerospace Bridge Warpage & X-Ray Residual Strains (NIST AM-Bench 2022)

- **Official Sources (US Public Domain, verified against official NIST `.sha256` files):**
  - 3D CAD STEP Blueprint ([doi:10.18434/mds2-2607](https://doi.org/10.18434/mds2-2607)): `AMB2022-01-AMMT-PartCAD.STEP` (`75 × 5 × 12.25 mm`, 127 B-Rep faces, 12 legs, 11 top ridges).
  - Synchrotron X-Ray Diffraction & CMM Deflection ([doi:10.18434/mds2-2711](https://doi.org/10.18434/mds2-2711)): **2,248** Cornell CHESS internal elastic strain voxels (`CHAL-AMB2022-01-RS`, official NIST `u_exp = 100 µε`) and **6** CMM top-ridge upward deflections after wire-EDM cut-off (`CHAL-AMB2022-01-PD`, `-0.003` to `+1.809 mm`, official NIST `u_exp = 0.002 mm`).
- **What was run:**
  1. Imported the official NIST `.STEP` directly via FormaMech's OpenCASCADE mesher (`import_cad_3d`) at `2.5 mm` (`4,531` TET4) and `1.8 mm` (`8,272` TET4) to compute real 3D FEM discretization uncertainty (`u_num`).
  2. Solved coupled finite-strain 3D thermo-mechanical equilibrium (`solve_3d_electro_thermal_mechanical`, `F = F_m F_th`, textbook IN718 `E = 200 GPa`, `ν = 0.29`, `α = 13 ppm/K`, zero tuning) for both as-built clamped (`~3.2 s`) and post-EDM cut-off springback (`~6.5 s`).
  3. Registered 3D FEM nodal fields onto all 2,248 synchrotron coordinates and 6 CMM ridges via `align_sensor_observations_to_mesh` (`0.789 mm` mean alignment distance).

![FormaMech Real-World Validation on NIST AM-Bench 2022](assets/validation/nist_ambench_2022_vv10_results.png)

### ASME V&V 10 Hybrid Grounding Results (Case #2)

| Study | Cal / Blind Holdout | Raw 3D FEM RMSE | Grounded RMSE | Bias Cut | Grounded `R²` | `2·u_val` | `E / (2·u_val)` | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **3 — Wire-EDM Bridge Warp (`u_z`)** | 3 / 3 ridges | 0.3054 mm (`r=0.9996`) | **0.0201 mm** | **93.4%** | **0.9978** | 0.0229 mm | 0.877 | **VALIDATED** |
| **1A — Synchrotron `e_xx` (20% scan)** | 450 / 250 voxels | 1,816.5 µε | **459.2 µε** | **74.7%** | **0.856** | 653.6 µε | 0.702 | **VALIDATED** |
| **1B — Synchrotron `e_zz` (20% scan)** | 450 / 250 voxels | 1,956.1 µε | **765.7 µε** | **60.9%** | **0.784** | 1,061.6 µε | 0.721 | **VALIDATED** |
| **2B — Unseen 4th Span (`X<=55 → X>=62`)** | 320 / 140 voxels | 1,523.9 µε | **979.5 µε** | **35.7%** | 0.410 | 1,642.7 µε | 0.596 | **VALIDATED** |
| **2A — Regime Shift (`Anchor → Thin Legs`)** | 180 / 200 voxels | 1,807.6 µε | 1,004.8 µε | 44.4% | 0.206 | 1,694.5 µε | 0.593 | **VALIDATED\*** (wide GP σ) |

### Active Synchrotron X-Ray Beamline Scan Reduction (10-Seed Random Baseline, 10 Seed Scans)

| Strain Component | Target Blind RMSE (µε) | FormaMech Active Scans | Random Mean Scans (10 seeds) | Synchrotron Scans Saved |
| :--- | ---: | ---: | ---: | ---: |
| **Horizontal `e_xx`** (`180` pool / `250` blind) | `<= 800` | **50** | `> 130` (curve `801 µε` at 130) | **> 61% (+72% vs pool)** |
| **Horizontal `e_xx`** (`180` pool / `250` blind) | `<= 700` | **89** | `> 130` | **> 31% (+51% vs pool)** |
| **Vertical `e_zz`** (`180` pool / `250` blind) | `<= 1,050` | **47** | 89 | **+47.2%** |
| **Vertical `e_zz`** (`180` pool / `250` blind) | `<= 1,000` (API headline) | **51** | 111.1 | **+54.1%** |
| **Vertical `e_zz`** (`180` pool / `250` blind) | `<= 950` | **79** | `> 130` (curve `975 µε` at 130) | **> 39% (+56% vs pool)** |

- **Canonical aggregate summary:** `docs/assets/validation/nist_ambench_2022_vv10_summary.json`
- **Reproduce locally:** `python scripts/validate_nist_ambench_2022.py`

---

## Case #3 — Finite-Strain Elastomer & Polymer DIC Discovery (`EUCLID` + Real 6-Hole SBR Rubber + 18 Polymer Coupons)

This three-pillar study stress-tests FormaMech's full finite-strain constitutive discovery and trust stack—**Polyconvex Neural Materials (`PANN`)**, **Adaptive POD + ESCW Hyperreduced FEMU**, **8-Check Material Admission (`admit`)**, **SNAP Safeguarded Preconditioning**, and **PI-CP Residual-Weighted Conformal UQ + 6-Layer ASME V&V 10 / VVUQ-70 Dossiers**—strictly on CPU with **zero stress labels used during DIC discovery**:

- **Pillar 1 — ETH Zurich EUCLID Noisy Plate-with-Hole DIC** ([EUCLID-code/EUCLID-hyperelasticity-NN](https://github.com/EUCLID-code/EUCLID-hyperelasticity-NN), Thakolkaran et al., *JMPS* 2022; eval-only benchmark fetched on demand into gitignored cache, never committed): `1,441` nodes / `2,752` triangles in 2D plane strain stretched up to `40% × 80%` (`J` up to `3.77`). Uses the strictly polyconvex isochoric–volumetric PANN invariant basis $(\bar{I}_1 - 3, (\bar{I}_1 - 3)^2, \bar{I}_2^{3/2} - 3\sqrt{3}, J + J^{-1} - 2, (J-1)^2)$ with exact zero stress at $F = I$. Because EUCLID DIC is synthetic noisy FEM data, FormaMech **strictly caps** its tier at `ExperimentalValidationTier.UNVALIDATED` (numerical identifiability only).
- **Pillar 2 — Real Physical 6-Hole Carbon-Black SBR Rubber Hexapod FE-DIC** (Costecalde, CNRS GeM / École Centrale de Nantes, [doi:10.5281/zenodo.10033038](https://doi.org/10.5281/zenodo.10033038), `CC-BY-4.0`): `1,814` camera nodes / `3,370` plane-stress triangles with `6` asymmetric holes measured via Ufreckles stereo-camera FE-DIC across multiaxial tension, `+X` shear, `-X` reverse shear, and `67%` extreme stretch (`499` frames). Calibrated on **pure vertical tension frames `60` & `120` only** (zero stress labels, zero shear seen) and evaluated strictly blind across unseen cross-mode shear and `67%` stretch. *Honest scope disclosure:* `ANR 1.2` supplies camera-measured full-field displacements without a global load-cell force vector, so FEMU identifies the nonlinear strain-energy shape and compressibility up to a scalar shear modulus.
- **Pillar 3 — Real Physical Polymer Uniaxial Tensile Specimens (18 Coupons)** (IPPT PAN Polymer Hyperelasticity, [doi:10.5281/zenodo.18617429](https://doi.org/10.5281/zenodo.18617429), `CC-BY-4.0`): absolute-MPa tensile validation up to `61.31%` strain (`5.533 MPa`) across `18` physical coupons in `3` groups (`e1`, `e2`, `e3`), testing both **Study 3A** (stratified `12` cal → `6` blind holdouts with empirical replicate scatter `u_exp = 0.1303 MPa`) and **Study 3B** (companion cross-batch shift probe `e1+e2 → e3` catching the `+0.38 MPa` physical batch shift fail-closed).

![FormaMech Track-2 Validation on EUCLID & Real Physical Rubber/Polymer DIC](assets/validation/euclid_dic_pann_4panel.png)

### Live Dark-Mode Animations (D3.js + Custom SVG + Playwright)

| ETH Zurich EUCLID Zero-Stress-Label Discovery (`40% × 80%` Biaxial + PI-CP) | Real Physical 6-Hole SBR Rubber FE-DIC (`Pure Tension → Blind Shear & 67% Stretch`) |
| :---: | :---: |
| ![EUCLID PANN Live](assets/validation/euclid_dic_pann_live.gif) | ![ANR 1.2 Real 6-Hole SBR Rubber Live](assets/validation/anr12_real_rubber_6hole_live.gif) |

### Quantitative Results Across All Three Pillars (Case #3)

| Pillar / Study | Kinematics & Mesh | ESCW Reduction / Train Split | Blind Holdout Error (PANN) | Neo-Hookean Baseline | Error Cut vs. NH | 8-Check Admit | PI-CP (`α=0.10`) | ASME V&V 10 Tier |
| :--- | :--- | :--- | ---: | ---: | ---: | :-: | :--- | :--- |
| **1A — EUCLID `Isihara` (`noise=low`)** | 2D Plane Strain (`1,441` nodes, `2,752` tris) | **`40/2,752` (`1.45%`)**; cal `10–60` → blind `70–80` | **Hidden `|P|`: `3.39%`** (`u`: `0.73%`, `R`: `0.24%`) | `18.17%` hidden `|P|` | **`-81.4%`** | **PASS** | **`QUALIFIED`** (`0.67×` width, `CV=0.29`, `ρ=0.96`, `88.6%` cov) | `UNVALIDATED` *(synthetic DIC)* |
| **1B — EUCLID `Isihara` (`noise=high`)** | 2D Plane Strain (`1,441` nodes, `2,752` tris) | **`40/2,752` (`1.45%`)**; cal `10–60` → blind `70–80` | **Hidden `|P|`: `3.48%`** (`u`: `0.75%`, `R`: `0.25%`) | `18.17%` hidden `|P|` | **`-80.9%`** | **PASS** | — | `UNVALIDATED` *(synthetic DIC)* |
| **1C — EUCLID `ArrudaBoyce` (`noise=low`)** | 2D Plane Strain (`1,441` nodes, `2,752` tris) | **`22/2,752` (`0.80%`)**; cal `10–40` → blind `50` | **Hidden `|P|`: `5.62%`** (`u`: `1.12%`, `R`: `2.20%`) | `12.87%` hidden `|P|` | **`-56.3%`** | **PASS** | — | `UNVALIDATED` *(synthetic DIC)* |
| **2 — Real 6-Hole SBR Rubber (`ANR 1.2`)** | 2D Plane Stress (`1,814` nodes, `3,370` tris, `6` holes) | Cal pure tension `fr 60,120` → blind `+X/-X` shear & `67%` stretch | **`0.509 mm` RMSE** (`2.71%` rel-L2, `≤ 2·u_val=0.860 mm`) | `0.560 mm` (`3.03%`) | **`-9.1%`** (`-18.6%` in `+X` shear) | **PASS** | **`QUALIFIED`** (`λ=0.25`, `89.6%` cov, `95.1%` conservative upper) | **`HOLDOUT_EXPERIMENTALLY_VALIDATED`** |
| **3A — Real Polymer 18 Coupons (Stratified)** | 3D Uniaxial (`18` real specimens, up to `61.3%` strain) | `9` fit + `3` PI-CP cal → `6` blind holdouts | **`0.233 MPa` RMSE** (`R²=0.970`, `≤ 2·u_val=0.264 MPa`) | `0.371 MPa` (`R²=0.926`) | **`-37.2%`** | **PASS** | **`QUALIFIED`** (`λ=0.25`, `94.6%` cov, `CV=0.17`) | **`HOLDOUT_EXPERIMENTALLY_VALIDATED`** |
| **3B — Real Polymer Cross-Batch Shift Probe** | 3D Uniaxial (`e1+e2 → e3`, `+0.38 MPa` stiffer batch) | `12` (`e1+e2`) → `6` (`e3`) vs. within-group `2·u_val=0.156 MPa` | `0.234 MPa` RMSE (`> 0.156 MPa`) | `0.407 MPa` | `-42.5%` | **PASS** | — | **`UNVALIDATED`** *(honestly caught shift)* |

- **SNAP Nonlinear Preconditioning Audit (EUCLID Step 80, `40% × 80%` stretch):**
  - Classical Newton required **`7` solves (`0.719 s`)**; SNAP accepted `2` safeguarded proposals and converged in **`3` classical solves (`0.397 s`, `1.81×` faster)** with **`1.51 × 10⁻¹³`** relative-L2 exact parity (`final residual = 6.15 × 10⁻¹²`, `min det F = 2.34`).
  - Under an adversarial random-folding proposer, SNAP accepted **`0` bad steps**, triggered cooldown automatically, and recovered cold FEM to **`0.0`** bit-identical parity.
- **Canonical aggregate summary:** `docs/assets/validation/euclid_dic_pann_summary.json`
- **Reproduce locally (CPU):** `python scripts/validate_euclid_dic_pann.py`

---

## Epistemic Scope & Honest Engineering Limits

1. **Kennedy–O'Hagan discrepancy grounding vs. PDE parameter calibration:**
   FormaMech's underlying 3D FEM (`y_sim`) strictly satisfies continuum equilibrium (`div σ = 0`), while the GP discrepancy term `δ_GP` in `y_grounded = ρ·y_sim + δ_GP` is an empirical bias corrector + uncertainty estimator. It is scientifically standard for debiasing a specific component family inside its calibrated envelope (ASME V&V 10), **not** a substitute for true PDE parameter calibration (`piginot.validation.inverse`) when extrapolating to new geometries or materials.
2. **Epistemic orthogonality preserved:** In every dossier across both studies, `numerical_claim_level` stayed strictly `NOT_VERIFIED` (independent of `ExperimentalValidationTier`), and duplicate CAL/HOLDOUT leakage probes were deterministically `REJECTED`.
3. **Noise-floor & extrapolation guardrails:** Active space-filling yields `44%–81%` physical test reduction above the experimental replicate floor and plateaus once inside irreducible manufacturing scatter. Similarly, `Study 2A` (`Anchor → Thin Legs`) demonstrates that statistical uncertainty calibration (`E ≤ 2·u_val`) should be paired with an explicit engineering uncertainty cap (`max_u_val`) before certifying extrapolated regimes.
