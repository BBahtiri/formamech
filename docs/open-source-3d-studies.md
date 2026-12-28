# Open-Source 3D PI-GINOT Studies (Studies 1–5)

This page documents five reproducible 3D neural operator studies run with FormaMech on
**six open-source, commercial-clean (`CC0-1.0`, `CC-BY-4.0` and `ODC-By-1.0`) public
datasets** spanning 3D conjugate heat transfer, cross-topology 3D structural mechanics,
blind 3D physical digital twinning, what a predicted start does for a 3D phase-field
fracture solve, and which of many jet engine brackets breaks first.

> **Pure-MIT Repository Hygiene & Third-Party Licences:** Raw external dataset files
> (`.npz`, `.zip`, `.xlsx`, `.csv`) and trained checkpoints derived from external
> datasets are **never** committed to Git or packaged in any wheel/sdist. Running
> `python scripts/studies_3d/fetch_open_source_3d_datasets.py` (or any study script
> directly) downloads and SHA-256-verifies upstream files strictly into the
> gitignored `.formamech-runs/datasets/` cache. Only pure-MIT reproduction runners,
> scrubbed aggregate verification summaries (`docs/assets/studies_3d/*_summary.json`),
> and self-generated visualizations live in Git. See
> [Third-Party Dataset Licences & Attribution](#third-party-dataset-licences-attribution)
> and [Upstream sources and licences](adr/upstream-sources.md) for full `CC-BY-4.0`
> notices.

---

## Executive Summary

| Study | Open-Source Dataset & Licence | 3D Physics & Scale | Key Quantitative Result | Epistemic Scope (ASME V&V 10) |
| :--- | :--- | :--- | :--- | :--- |
| **Study 1 — 3D Multiphysics CHT** | `UARK-NED3/ColdPlate-CFD-2000sims` ([doi:10.5061/dryad.k0p2ngfp5](https://doi.org/10.5061/dryad.k0p2ngfp5), `CC0-1.0`) | `55,242`-node 3D dual-chip cold plate (turbulent `k-ω` SST CHT) | **`4.81 K`** 3D RMSE (**`R² = 0.9829`**, `1.23%` rel-L2); **`0.014 Pa`** Δp MAE; **`0.13%`** 1st-Law residual; **`277 ms`** CPU; **conformal coverage `5/5` gates passed** | Numerical verification vs. blind held-out ANSYS Fluent 3D CFD (`experimental_validation = False`) |
| **Study 2 — Cross-Geometry 3D Mechanics** | `HaomingLuo/AgentFEM-Bracket-Elasticity` & `AgentFEM-Pipe-Components` (`CC-BY-4.0`) | Unified `832K`-param `MultiTopologyOperator3D` across **3 CAD families** (zero family IDs) | Unseen brackets **`5.24%`** (`4.55×` lower than v1), elbows **`2.09%`**, pipes **`1.84%`**; **`0.0 mm`** clamp error; **`100%` OOD refusal (`7/7`)**; **`5.2 s`** 3D LoRA on `3.2 m` industrial elbows | Numerical verification vs. blind held-out external 3D FEM geometries (`experimental_validation = False`) |
| **Study 3 — 3D Structural Digital Twin** | `SUM4Re` FOS Steel Beam ([doi:10.5281/zenodo.22686007](https://doi.org/10.5281/zenodo.22686007), `CC-BY-4.0`) | `4,551`-node (`13,653`-DOF) `TET10` reclaimed `IPE 200` crane beam (`L = 4,900 mm`), trained on **0 lab labels** | **`1.44 ms/frame` (`694 Hz`, `3,287×` vs. `4.73 s` 3D FEM)**; unseen 3D FEM `1.70%` u / `0.19%` peak VM; **strictly blind on `21,327` real FOS samples (`TEST2 & TEST3`): `10.71 µε` RMSE (`3.18%` NRMSE, `R² = 0.9750`)**, inverse load `0.92 kN` (`R² = 0.897`), `92.9%` prop-removal detection | Dual separation: numerical `HOLDOUT_VERIFIED` on 8 unseen 3D FEM cases + blind physical validation on `21,327` real FOS samples (`TEST1` used only to localize 4 gauge x-coords) |
| **Study 4 — 3D Phase-Field Fracture With a Predicted Start** | `CARPIUC` Mortar Fracture ([doi:10.5281/zenodo.3233491](https://doi.org/10.5281/zenodo.3233491), `CC-BY-4.0`) | `496`-node (`1,488`-DOF) 3D AT2 Miehe spectral-split fracture (`70×70×280 mm`, `a₀ = 35 mm`) vs. **6 physical coupons** | On unseen Bažant `G_f0 = 0.04584 N/mm`: the same crack (damage within `1.6e-4`) and the same highest load (`3,198 N`) from either start, **no reliable gain in solves** (`267 → 277` on one mesh, `421 → 173` on another), and another crack once it has run through ([corrected in December 2026](#what-was-corrected)) | Two converged 3D AT2 solves compared with each other + transparent physical comparison against 6 RILEM 50-FMC coupons |
| **Study 5 — Which Jet Engine Bracket Breaks First?** | `DeepJEB` ([doi:10.1115/1.4067089](https://doi.org/10.1115/1.4067089), `ODC-By-1.0`) | Neural operator with `5.2 M` weights from the shape of a bracket to the stress in it, on `58 × 96 × 36` cells, taught on `1,843` brackets | Median error of the breaking load **`3.8 %`** on `45` unseen brackets (simpler methods from the same lessons: `7.2 %` and more); **`41 of 45`** break within `10 mm` of a place it named; `44 of 45` within its 90 % band; **`0.9 s`** a bracket, without a mesh | Numerical verification vs. FormaMech's own phase-field solves of the unseen brackets (`experimental_validation = False`) |

---

## Study 1 — 3D Multiphysics Conjugate Heat Transfer (Dual-Chip Cold Plate)

- **Upstream Dataset:** `UARK-NED3/ColdPlate-CFD-2000sims` (University of Arkansas, NED3), Dryad [doi:10.5061/dryad.k0p2ngfp5](https://doi.org/10.5061/dryad.k0p2ngfp5), paper [doi:10.1016/j.aitf.2026.100040](https://doi.org/10.1016/j.aitf.2026.100040), **`CC0-1.0` (Public Domain)**.
- **Setup:** `120` turbulent `k-ω` SST ANSYS Fluent 3D CHT simulations (`55,242` nodes across `zx-mid`, `yz-mid`, and `bottom` planes inside a `100 × 69 × 200 mm` dual-chip liquid-cooled cold plate), split strictly `80 TRAIN / 16 DEV / 24 BLIND HOLDOUT`.
- **Operator:** FormaMech native `Multiphysics3DOperator` (`493,282` parameters, 32-channel Vector-BC surface tokens + 8-channel chip source tokens, separate thermal/hydraulic FiLM heads) trained for `650` epochs on CPU with explicit 1st-Law thermodynamic energy conservation and 2nd-Law thermal admissibility barriers.

![Study 1: 3D Multiphysics CHT Cold Plate — 55,242-node temperature field accuracy, 1st-Law energy conservation, conservative conformal bands, and Pareto sweep](assets/studies_3d/fig1_study1_multiphysics_3d.png)

*Visualization generated by FormaMech from derived evaluation metrics on `UARK-NED3/ColdPlate-CFD-2000sims` (`CC0-1.0`).*

### Blind Holdout Results (`24` Unseen 3D CFD Cases)

| Quantity of Interest | Mean Abs Error | Max Abs Error | Split-Conformal Coverage (`α = 0.10`) | Conservative Upper-Bound Gate |
| :--- | ---: | ---: | :---: | :---: |
| **3D Temperature Field (`55,242` nodes)** | `3.41 K` MAE / **`4.81 K` RMSE** | `1.23%` rel-L2 (**`R² = 0.9829`**) | — | — |
| **Chip 1 `T_max`** | **`1.01 K`** | `2.30 K` | `24 / 24` (`100%`) | **PASS** |
| **Chip 2 `T_max`** | **`0.73 K`** | `2.28 K` | `24 / 24` (`100%`) | **PASS** |
| **Outlet `T_avg`** | **`0.058 K`** | `0.214 K` | `24 / 24` (`100%`) | **PASS** |
| **Channel 1 Pressure Drop `Δp₁`** | **`0.0141 Pa`** | `0.0410 Pa` | `23 / 24` (`95.8%`) | **PASS** |
| **Channel 2 Pressure Drop `Δp₂`** | **`0.0135 Pa`** | `0.0533 Pa` | `23 / 24` (`95.8%`) | **PASS** |
| **1st-Law Energy Balance Residual** | **`0.129%`** | — | Inference: **`277.3 ms`** / 55k nodes (CPU) | **5 / 5 PASS** |

- **Aggregate summary:** `docs/assets/studies_3d/study1_multiphysics_3d_summary.json`
- **Reproduce locally:** `python scripts/studies_3d/study1_multiphysics_3d.py`

---

## Study 2 — Cross-Geometry 3D Mechanics, Topology OOD Gate & 3D LoRA Transfer

- **Upstream Datasets (`CC-BY-4.0`):** `HaomingLuo/AgentFEM-Bracket-Elasticity` and `HaomingLuo/AgentFEM-Pipe-Components` (Haoming Luo et al., HuggingFace; attributed under `CC-BY-4.0`, raw files not redistributed).
- **Setup:** **One unified `832,203`-parameter `MultiTopologyOperator3D`** trained jointly across three distinct 3D CAD families with **zero family IDs passed** (`128` Genus-4 brackets with `χ = -6` + `14` Genus-1 curved pipe elbows with `χ = 0` + `14` Genus-1 straight pipes with `χ = 0`, using Buckingham-Π physics normalization, `2×`-denser Q2-subdivided pipe surfaces, exact 3D ADF Dirichlet clamp lifting, and `1,024` dense queries/step for `2,000` epochs).

![Study 2: Unified MultiTopologyOperator3D across unseen brackets, curved elbows, and straight pipes, plus 100% OOD refusal and 3D LoRA transfer](assets/studies_3d/fig2_study2_cross_geometry_3d.png)

![Study 2 Upgrade Deep-Dive: 4.55x reduction in unseen bracket error from v1 to v2 through full corpus, Q2 surface refinement, and unified capacity scaling](assets/studies_3d/fig4_study2_upgrade_deepdive.png)

*Visualizations generated by FormaMech from derived evaluation metrics on `HaomingLuo/AgentFEM-Bracket-Elasticity` and `HaomingLuo/AgentFEM-Pipe-Components` (Haoming Luo et al., `CC-BY-4.0`).*

### Level 1 — Unseen Cross-Geometry Blind Holdout (`28` Unseen 3D Parts, Zero Family IDs)

| 3D CAD Family | Topology (`g`, `χ`) | Blind Cases | Mean `u` Rel-L2 | Median `u` Rel-L2 | Compliance Rel Err | Clamped Max Err | Mean Infer (CPU) | OOD Accept |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Brackets** | `g = 4, χ = -6` | 16 | **`5.24%`** | `4.41%` | `1.83%` | **`0.0 mm`** | `24.8 ms` | `100%` |
| **Pipe Elbows** | `g = 1, χ = 0` | 6 | **`2.09%`** | `1.57%` | `0.11%` | **`0.0 mm`** | `39.1 ms` | `100%` |
| **Straight Pipes** | `g = 1, χ = 0` | 6 | **`1.84%`** | `1.85%` | `0.18%` | **`0.0 mm`** | `42.7 ms` | `100%` |

### Level 2 (OOD Refusal) & Level 3 (`3.2 m` Industrial Power-Elbow 3D LoRA Transfer)

- **Topology & Geometry OOD Gate (`MultiTopologyOODDetector3D`, threshold `5.16`):** **`7 / 7` (`100%`) OOD probes deterministically refused** — the unseen Genus-0 solid brick (`χ = +2`) is rejected immediately as `TOPOLOGY_REFUSED`, and all 6 out-of-family industrial power-plant elbows score `12.79–25.63 > 5.16` (`OUT_OF_DISTRIBUTION`).
- **Budgeted 3D LoRA Transfer (`2` adaptation geometries → `4` blind `35,280`-DOF industrial elbows):** Injecting only **`14,808` trainable adapter parameters (`1.75%` of weights, `5.23 s` wall time)** drops mean blind displacement error from **`23.03%` (zero-shot)** to **`12.54%`** — beating from-scratch training (**`16.68%`**, `8.78 s`) while keeping exact **`0.0 mm`** Dirichlet clamping.

- **Aggregate summary:** `docs/assets/studies_3d/study2_cross_geometry_3d_summary.json`
- **Reproduce locally:** `python scripts/studies_3d/study2_cross_geometry_3d.py`

---

## Study 3 — Real-Time 3D Structural Digital Twin on Real Experimental FOS Steel Beam (`SUM4Re`)

- **Upstream Dataset (`CC-BY-4.0`):** `SUM4Re: FOS steel beam dataset (Jolastokieta pilot site, Basque Country, Spain)`, Jose Carlos Jimenez Fernandez & Mikel Ezquerro (EU SUM4Re / MOYUA), Zenodo [doi:10.5281/zenodo.22686007](https://doi.org/10.5281/zenodo.22686007) (`sha256: 31133a36999d34384dc686dbd2040ec3e95f0251297bbfc411236a710b40722b`, `41,871` real time-series rows across 6 load tests with 3 hydraulic jacks `C1–C3` and 4 distributed fiber-optic strain gauges `CH4, CH5, CH7, CH8`, under two physical boundary regimes: `CON PUNTALES` propped vs. `SIN PUNTALES` unpropped).
- **3D Physics Model & Zero-Lab-Label Operator:** Rebuilt the reclaimed European `IPE 200` crane steel beam (`L = 4,900 mm`, end stub columns, removable right prop footplate) in OpenCASCADE and meshed it with **`4,551` nodes (`13,653` DOFs, `2,142` quadratic `TET10` elements)**. Trained a `505,899`-parameter 3D PI-GINOT (`Surface3DEnergyOperator` with exact 3D base-clamp lifting, `95.2 s` CPU) strictly on `24` 3D `TET10` FEM anchors (**zero experimental FOS strain labels ever enter training**). Only `TEST1` was used to localize the 4 lower-flange FOS gauge x-coordinates (`490, 1440, 2620, 3830 mm`); `TEST2` and `TEST3` (`21,327` physical samples) are **strictly blind**.

![Study 3: Real-time 694 Hz 3D structural digital twin on SUM4Re FOS crane steel beam — blind strain match, inverse load recovery, prop-removal detection, and hidden pin stress surge](assets/studies_3d/fig5_study3_digital_twin_3d.png)

![Study 3 Live Replay: 3D PI-GINOT digital twin tracking live fiber-optic strains, inverse loads, and uninstrumented 3D von Mises stress redistribution](assets/studies_3d/study3_digital_twin_3d_live.gif)

*Visualizations generated by FormaMech from derived 3D FEM/PI-GINOT outputs and evaluation curves against the `SUM4Re` FOS steel beam dataset (Jose Carlos Jimenez Fernandez & Mikel Ezquerro, [doi:10.5281/zenodo.22686007](https://doi.org/10.5281/zenodo.22686007), `CC-BY-4.0`).*

### Numerical Verification & Strictly Blind Experimental Validation (`21,327` Physical Samples)

| Verification Layer | Metric | Verified Value |
| :--- | :--- | :--- |
| **Numerical Holdout (`8` unseen 3D `TET10` FEM cases)** | Displacement / von Mises / Peak VM error | **`1.70%`** `u` rel-L2 · **`6.33%`** VM rel-L2 · **`0.19%`** peak VM err |
| **Online 3D Digital-Twin Latency (CPU)** | Per-frame 3D field inference vs. cold 3D FEM | **`1.44 ms/frame` (`694 Hz`)** vs. `4.73 s` 3D FEM (**`3,287×` faster**) |
| **Blind Physical Validation (`TEST2 & TEST3`, `21,327` samples)** | Forward FOS microstrain RMSE / NRMSE / `R²` | **`10.71 µε` RMSE** · **`3.18%` NRMSE** · **`R² = 0.9750`** |
| **Inverse Load Recovery (`0` load cells, FOS only)** | Per-jack force RMSE / `R²` on blind tests | **`0.92 kN` RMSE** · **`R² = 0.8969`** |
| **Blind Support-Loss Detection (`CH8` physics residual)** | Propped vs. unpropped classification accuracy | **`92.9%`** mean across all 4 blind tests (`100%` on `TEST2` CON/SIN, `99.8%` on `TEST3` CON, `71.7%` on `TEST3` SIN) |
| **Hidden 3D Hot-Spot Discovery (Uninstrumented Pin)** | Peak 3D von Mises stress upon prop removal | **`97.5 MPa → 264.2 MPa`** (`2.1–2.8×` stress surge approaching `275 MPa` S275 steel yield while bottom-flange FOS rises only `+5%`) |

- **Aggregate summary:** `docs/assets/studies_3d/study3_digital_twin_3d_summary.json`
- **Reproduce locally:** `python scripts/studies_3d/study3_digital_twin_3d.py`

---

## Study 4 — 3D Phase-Field Fracture With a Predicted Start (`CARPIUC`)

- **Upstream Dataset (`CC-BY-4.0`):** `CARPIUC Concrete/Mortar Fracture Benchmark` (LMT, ENS Paris-Saclay / CNRS UMR 8535), Martin Poncelet & A. Carpiuc-Prisacari, Zenodo [doi:10.5281/zenodo.3233491](https://doi.org/10.5281/zenodo.3233491) — 6 physical notched mortar 3-point-bending RILEM 50-FMC coupons (`ep3, ep4, ep5, ep6, ep7, ep20`, `70 × 70 × 280 mm`, `a₀ = 35 mm`, span `S = 250 mm`, `E = 20.03 GPa`, `ν = 0.20`, mean experimental peak load `1,605 ± 142 N`, elastic clip-gauge stiffness `K_cmod = 61.1 ± 9.1 kN/mm`).
- **Setup:** Built the 3D notched beam in OpenCASCADE (`496` nodes, `1,488` DOFs, `1,809` `TET4` cells, `l_c = 16 mm`) and solved coupled 3D AT2 Miehe spectral-split phase-field fracture (`solve_phase_field_fracture`) across 16 incremental load steps (`u_end = 0.16 mm`). Trained a `256,836`-parameter 3D PI-GINOT (`41 s` CPU) on 4 fracture toughness values `G_c ∈ {0.026, 0.036, 0.058, 0.078} N/mm` and used it only for the **first guess of each load step** of the converged 3D staggered solve, on the **unseen** Bažant initial toughness `G_f0 = G_F / 2.5 = 0.04584 N/mm`.

![Linear solves per load step on two meshes with and without the operator, the difference of the damage between the two starts, and the load over the opening of the notch beside six tested beams](assets/studies_3d/fig6_study4_phase_field_3d.png)

*Figure drawn from the two runs below and physical comparison against the `CARPIUC` mortar fracture benchmark (Martin Poncelet & A. Carpiuc-Prisacari, [doi:10.5281/zenodo.3233491](https://doi.org/10.5281/zenodo.3233491), `CC-BY-4.0`).*

### Unseen toughness (`G_f0 = 0.04584 N/mm`): start from the step before, or from the operator

The same script on two meshes of the same size (496 nodes, 1,809 cells), made by two versions of the mesher:

| | Mesh 1 (Gmsh 4.15, the version FormaMech installs) | Mesh 2 (Gmsh 5.0) |
| :--- | ---: | ---: |
| **Linear solves, 16 steps** (step before → operator) | `267 → 277` | `421 → 173` |
| Until the highest load (steps 1 to 8) | `47 → 57` | `47 → 59` |
| In the step that takes the most | `47 → 24` | `239 → 12` |
| **Highest load** | `3,198 N`, both | `3,196 N`, both |
| **Same crack from both starts** | up to step 10 (damage within `1.6e-4`) | up to step 9 (within `9.7e-5`) |
| Difference at the end: movement, damage, crack energy | `4.9 %`, `15 %`, `3.6 %` | `7.2 %`, `29 %`, `4.9 %` |

- **Before the crack runs, the operator's start costs a little.** The step before is already a good guess there.
- **When the crack runs through, the start decides which crack it is.** The load steps are too long to follow the crack at that point, and more than one crack is in balance with the load after the jump. Both runs end in a solution that meets the solver's tolerance, but not in the same one, so their solves are not a like-for-like gain.
- **For the load at which a part breaks,** use [`multiphysics.solve_phase_field_fracture_3d`](breaking-load.md). It follows the energy that the crack takes and not steps of the load, so there is no jump to get wrong.
- **The operator alone, without the solver,** runs 50 toughness values within the scatter of the tests (`±16.4 %`) in `3.9 s`. Its mean highest load is `3,705 N`, 16 % above the solver's at the mean toughness, so use it to see a trend, not a load.

#### What was corrected

Until December 2026 this page said that the operator saves 22.3 % of the solves and is `1.33×` faster, with the same end state. That was measured with an earlier solver. The present one needs fewer solves from the step before, and the script had to be corrected to run on it: it allowed 55 passes in each load step, and the step in which the crack runs through can need more. With enough of them all steps settle, and neither the gain nor the match of the end states holds on both meshes.

- **ASME V&V 10 Epistemic Transparency (Physical Mortar Comparison):** Elastic 3D FEM clip-gauge stiffness (`69.3 kN/mm`) aligns closely with the 6 physical CARPIUC coupons (`61.1 ± 9.1 kN/mm`), while peak brittle AT2 load (`3,198 N` at `G_f0 = 0.04584 N/mm`, `5,067 N` at uncalibrated total RILEM `G_F = 0.1146 N/mm`) vs. real mortar (`1,605 ± 142 N`) transparently exposes the well-known quasi-brittle cohesive-zone vs. brittle AT2 + coarse-`TET4` modeling gap (Bažant & Becq-Giraudon 2002) rather than hiding it via post-hoc curve fitting. The cohesive model that came later breaks the same beam at `1,512 N` and `1,381 N` (length scale 10 and 5 mm), with nothing fitted to the tests ([how it is checked](breaking-load.md#how-it-is-checked)).
- **Aggregate summary:** `docs/assets/studies_3d/study4_phase_field_3d_summary.json`
- **Reproduce locally:** `python scripts/studies_3d/study4_phase_field_3d.py`

## Study 5 — Which Jet Engine Bracket Breaks First? (`DeepJEB`)

- **Upstream dataset (`ODC-By-1.0`):** DeepJEB, 2,138 jet engine brackets that a generative model made, each with four bolt holes and a pin at the same places, and their elastic stress under four loads: S. Hong, Y. Kwon, D. Shin, J. Park, N. Kang, *J. Mech. Des.* 147(4), 041703 (2025), [doi:10.1115/1.4067089](https://doi.org/10.1115/1.4067089), [on Hugging Face](https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB).
- **Question:** cast in grey iron (GJL-250) instead of printed in titanium, at which pull on the pin does each bracket break, and where? The [phase-field solver](breaking-load.md) needs minutes for each.
- **Setup:** a [judge of designs](judge-designs.md) learned the elastic stress in 1,843 brackets. 58 others, broken by the solver, set its factor and its error band. The exam is 45 brackets out of DeepJEB's own test split. Which ones was written down before the operator was trained, and it was asked about each once.

### 45 brackets the operator had not seen

| What says it | Error of the breaking load, median | 90 % of brackets within | Breaks within 10 mm of the first place | ... of one of its places |
|---|---:|---:|---:|---:|
| **The judge** (operator, no solve) | 3.8 % | 10 % | 32 of 45 | 41 of 45 |
| One elastic solve of the bracket itself, on a mesh of its own | 3.6 % | 9.7 % | 31 of 45 | 43 of 45 |
| Regression on 40 shape modes, from the same lessons | 7.2 % | 27 % | 7 of 45 |  |
| The most similar bracket among the lessons | 14 % | 40 % | 13 of 45 |  |
| The same answer for every bracket | 23 % | 46 % | 9 of 45 |  |

- **The band held** 44 of 45 of the breaking loads, and promises 90 % (−20 % to +24 %).
- **The place comes with the load.** The simpler methods guess the load from the shape as a whole, and mostly miss where a bracket is weak.
- **One elastic solve of the same bracket is more accurate than the operator,** because the operator learns from such solves. What the operator saves is the mesh and the solve: 0.9 s for each bracket, from the STL file.
- **The solver does not need the operator to find the weak place.** Ten of the brackets behind the band were solved twice on the same mesh: with the places that the solver names from its own first solve, and with a fine mesh at the operator's three places. Both broke within 3 mm of each other on all ten, and the loads were within 2 % of each other. The first bracket was repeated with 160,000 instead of 60,000 nodes to start within, with the same result. The solver that this study was first made with looked only at its most stretched spot, and on these brackets came out up to 8 % higher than now.
- **What it is not:** nobody cast and broke these brackets. The errors are against FormaMech's phase-field solver on meshes that start within 60,000 nodes. On two brackets, 100,000 nodes gave a load 2.4 % and 4.8 % higher.
- **Aggregate summaries:** `docs/assets/studies_3d/study5_bracket_judge_3d_summary.json`, `docs/assets/studies_3d/study5_bracket_starts_3d_summary.json`
- **Reproduce locally:** `python scripts/studies_3d/study5_bracket_judge_3d.py lessons`, then `teach`, `break`, `exam` and `starts`. It streams 122 GB and takes most of a day on four processor cores.

---

## Reproducing All Five Studies Locally

All five runners are pure-MIT Python scripts under `scripts/studies_3d/` and write
all caches, meshes, checkpoints, and outputs strictly inside gitignored
`.formamech-runs/`:

```bash
# 1. Install FormaMech with 3D CAD, verification, and ML dependencies
python -m pip install -e ".[cad-gpl,verify,ml]"

# 2. Download and SHA-256-verify all 5 upstream datasets into .formamech-runs/datasets/
python scripts/studies_3d/fetch_open_source_3d_datasets.py

# 3. Run any study individually (each script also auto-fetches its dataset if missing)
python scripts/studies_3d/study1_multiphysics_3d.py
python scripts/studies_3d/study2_cross_geometry_3d.py
python scripts/studies_3d/study3_digital_twin_3d.py
python scripts/studies_3d/study4_phase_field_3d.py

# 4. Study 5 fetches DeepJEB itself, and takes most of a day on four processor cores
python -m pip install -e ".[cad-skin]"
for stage in lessons teach break exam; do
  python scripts/studies_3d/study5_bracket_judge_3d.py $stage
done
```

---

## Third-Party Dataset Licences & Attribution

FormaMech itself is released under the **MIT License** (`LICENSE`). None of the
external dataset files below are redistributed in this repository; users fetch them
directly from their canonical upstream repositories under each dataset's respective
licence:

| Dataset | Authors / Institution | Canonical DOI / URL | Licence | Attribution & Modification Notice |
| :--- | :--- | :--- | :---: | :--- |
| **ColdPlate-CFD-2000sims** | University of Arkansas (NED3) | [doi:10.5061/dryad.k0p2ngfp5](https://doi.org/10.5061/dryad.k0p2ngfp5) · [doi:10.1016/j.aitf.2026.100040](https://doi.org/10.1016/j.aitf.2026.100040) | `CC0-1.0` | Public Domain dedication; raw `.npz` files not redistributed. |
| **AgentFEM-Bracket-Elasticity** | Haoming Luo et al. | [huggingface.co/datasets/HaomingLuo/AgentFEM-Bracket-Elasticity](https://huggingface.co/datasets/HaomingLuo/AgentFEM-Bracket-Elasticity) | `CC-BY-4.0` | Attributed to Haoming Luo et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw zips/CSVs not redistributed or modified; Study 2 figures plot FormaMech evaluation metrics. |
| **AgentFEM-Pipe-Components** | Haoming Luo et al. | [huggingface.co/datasets/HaomingLuo/AgentFEM-Pipe-Components](https://huggingface.co/datasets/HaomingLuo/AgentFEM-Pipe-Components) | `CC-BY-4.0` | Attributed to Haoming Luo et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw meshes/NPZs not redistributed or modified; Study 2 figures plot FormaMech evaluation metrics. |
| **SUM4Re: FOS steel beam dataset** | Jose Carlos Jimenez Fernandez & Mikel Ezquerro (EU SUM4Re / MOYUA) | [doi:10.5281/zenodo.22686007](https://doi.org/10.5281/zenodo.22686007) | `CC-BY-4.0` | Attributed to J. C. Jimenez Fernandez & M. Ezquerro under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw `.xlsx` & embedded figures not redistributed; Study 3 plots derived digital-twin validation curves. |
| **CARPIUC Mortar Fracture Benchmark** | Martin Poncelet & A. Carpiuc-Prisacari (LMT, ENS Paris-Saclay / CNRS UMR 8535) | [doi:10.5281/zenodo.3233491](https://doi.org/10.5281/zenodo.3233491) | `CC-BY-4.0` | Attributed to M. Poncelet & A. Carpiuc-Prisacari under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw coupon CSVs/PDFs not redistributed; Study 4 plots FormaMech 3D phase-field results alongside aggregate coupon envelopes. |
| **DeepJEB** | S. Hong, Y. Kwon, D. Shin, J. Park & N. Kang (KAIST), *J. Mech. Des.* 147(4), 041703 | [huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB](https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB) · [doi:10.1115/1.4067089](https://doi.org/10.1115/1.4067089) | `ODC-By-1.0` | Contains information from DeepJEB, which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Shapes, stress fields and the operator trained on them are not redistributed; Study 5 gives errors and breaking loads of single brackets by their number. |

See also [Real-world experimental validation (V&V 10)](real-world-validation.md) for
Attia et al. (*Nature* 2020) and NIST AM-Bench 2022 benchmarks, and
[Upstream sources and licences](adr/upstream-sources.md) for the complete repository
provenance record.
