# Budget-aware design selection

You have a pool of candidate designs, an engineering goal, and a limited budget of solver runs or wall-clock time. Two practical questions follow: **which solve changes the decision**, and **what does the evidence let you conclude** once the budget runs out?

FormaMech's v0.6 decision engine answers both. It binds a candidate pool, an objective, feasibility requirements, and multi-fidelity budgets into a hashed **decision contract** (`formamech.decision-contract-v1`), allocates screening and high-fidelity solves across tiers, and returns a signed **decision report** (`formamech.decision-report-v1`) that separates verified solver receipts from caller-supplied tables and never lets a marginal surrogate band close a decision by itself.

> **Epistemic status (ASME V&V 10):** Decision contracts, selection audits, and benchmarks establish numerical agreement with the discrete high-fidelity solver only (`numerical_only: true`, `experimental_validation_tier: UNVALIDATED`). Marginal prediction bands do not certify global optimality after selection, and physical experimental validation is earned separately via `validate.experimental_vv10` (see [Real-world experimental validation](real-world-validation.md)).

## 1. Why calibrated models still miss winners (Study 5 finding)

A neural-operator [judge of designs](judge-designs.md) can be well calibrated on average and still rank the true winner outside the top spot. In FormaMech's Study 5 DeepJEB benchmark ([Open-source 3D studies](open-source-3d-studies.md), `docs/assets/studies_3d/study5_bracket_judge_3d_summary.json`), the judge evaluated 45 unseen grey cast iron brackets (load factor × `35.58577 kN`, `0.92 s` per bracket vs `156.8 s` median phase-field solve time):

- Median breaking-load error was **3.8 %** (`0.0381`), and **44 of 45** solver breaking loads fell inside the 90 % split-conformal prediction bands (−20 % to +24 % around the point estimate).
- Yet the phase-field solver's strongest bracket, **`14_107`** (**`85.95 kN`**), ranked only **6th** under the model (**`74.73 kN`**, prediction band `60.13` to `92.88 kN`).
- Meanwhile, the model's top-ranked bracket, **`12_525`** (`83.16 kN` predicted), carried **`82.39 kN`** in the solver — falling short of `14_107` by `3.56 kN` (`4.14 %`).

Counting every subset of size `n` out of the 45 brackets exactly (zero Monte Carlo variance via `replay_study5_deepjeb()`) shows how quickly a top-1 surrogate shortlist misses the best design as the pool grows:

| Pool size | Shortlist `k = 1` | Shortlist `k = 2` | Shortlist `k = 3` | Shortlist `k = 5` | Shortlist `k = 6` |
|---:|---:|---:|---:|---:|---:|
| **10** | 70.1 % (`70.05%`) | 90.8 % (`90.81%`) | 98.3 % (`98.31%`) | >99.9 % (`99.99%`) | >99.9 % (`99.9999%`) |
| **20** | 48.0 % (`48.01%`) | 64.4 % (`64.41%`) | 83.0 % (`82.99%`) | 99.5 % (`99.52%`) | >99.9 % (`99.9988%`) |
| **30** | 30.7 % (`30.74%`) | 34.6 % (`34.64%`) | 47.2 % (`47.15%`) | 92.7 % (`92.71%`) | 100.0 % (`100.00%`) |
| **45** | 0.0 % (`0 / 1`) | 0.0 % (`0 / 1`) | 0.0 % (`0 / 1`) | 0.0 % (`0 / 1`) | 100.0 % (`1 / 1`) |

Two statistical properties explain why bands alone do not fix this:

1. **Constant-factor conformal bands preserve point-estimate rank order.** `JudgeBand` scales every point estimate by fixed lower and upper conformal factors (`exp(−log_width)` and `exp(+log_width)`). Ordering candidates by upper confidence bound (`ucb_conformal`) therefore produces the exact same shortlist as ordering by the point estimate (`top_k_model`) whenever every design shares the same multiplicative band.
2. **Marginal coverage is not a post-selection optimality proof.** A 90 % split-conformal band guarantees pointwise coverage on a fresh draw, not simultaneous coverage across an entire unverified pool after selecting the apparent winner (Poiani et al., NeurIPS 2024; Jin & Ren, JRSS B 2025). Every emitted `DecisionReport` includes a `selection_audit` block reporting the unverified count, the number of band straddlers, and the naive Bonferroni simultaneous lower bound `max(0, 1 − m · (1 − p))`, making explicit why marginal bands never close a `find_best` decision.

## 2. Harness capabilities

The decision engine shares three capabilities across the CLI (`formamech agent invoke`), the Python SDK (`FormaMechAgentHarness`), and MCP (`invoke_capability`). They pair with the single-part [judge of designs](judge-designs.md) and [requirement contracts](requirement-contracts.md):

| Capability | Cost class | What it does |
| --- | --- | --- |
| `design.set_decision_contract_3d` | no solve (`ZERO_SOLVE`) | Freezes `decision_contract_3d.json` (candidates, objective, requirements, budgets) bound to the workspace `design_brief_3d.json`. |
| `design.select_candidate_3d` | surrogate / advisory (`SURROGATE`) + receipt verification | Runs the multi-fidelity selection policy, verifies any supplied workspace receipts, updates `results_3d/decision_report_3d.json`, and returns `recommended_next_verifications`. |
| `design.benchmark_selection_policies` | no solve (`ZERO_SOLVE`) | Runs exact Study 5 combinatorial replay and/or calibrated matched-wall-time multi-fidelity benchmarks, saving `results_3d/decision_benchmark_3d.json`. |

## 3. Decision contracts (`formamech.decision-contract-v1`)

A `DecisionContract` defines the pool-level question before solves are spent. Unlike a single-part [requirement contract](requirement-contracts.md), it covers up to `10,000` candidates and up to `24` feasibility requirements, and does not block session completion.

### Objectives and quantities of interest

Supported `objective` values:

| Objective | Meaning | Requirement rules |
| --- | --- | --- |
| `find_best` | Maximize or minimize `objective_qoi` among candidates that satisfy every requirement. | Requirements optional. `RESOLVED` only when at least one converged verified feasible candidate exists and every other candidate is either converged-verified or ruled out by a trusted certified bound (`is_certified_bound=True`). |
| `find_any_above_threshold` | Find any candidate that meets every requirement window. | At least one requirement required. `RESOLVED` as soon as one converged verified candidate satisfies all requirements. |
| `lightest_feasible` | Minimize `mass_g` or `volume_cm3` subject to all requirements. | At least one requirement required; `objective_qoi` must be `mass_g` or `volume_cm3` with `objective_sense: "minimize"`, and every candidate must declare that size metric. `RESOLVED` when the lightest converged verified feasible candidate is lighter than or equal to every candidate not yet converged-verified infeasible (exact mass pruning). |

Supported quantities (`DECISION_QOIS`) cover all 8 [requirement-contract QoIs](requirement-contracts.md#1-what-a-window-can-hold) (`stiffness_n_per_mm`, `max_displacement_mm`, `peak_von_mises_mpa`, `safety_factor`, `mass_g`, `cycles_until_crack`, `cycles_to_break`, `breaking_load_factor`) plus `breaking_load_n` (N) and `volume_cm3` (cm³).

### Budgets and fail-closed stopping rules

Every contract specifies a `DecisionBudget`:

- `max_high_fidelity_solves` (required integer ≥ 1)
- `max_mid_fidelity_solves` (optional integer ≥ 0; defaults to an internal cap derived from `mid_fidelity_top_k` and `max_high_fidelity_solves` or remaining wall budget while reserving high-fidelity budget)
- `max_screening_evals` (optional integer ≥ 0 for model-surrogate screening)
- `max_wall_seconds` (optional strictly positive wall-clock limit across screening and verification)
- `max_physical_tests` (reserved integer ≥ 0, default `0`; physical test execution is deferred to a later release)
- `unit_costs_seconds` (optional map of `FidelityTier` → seconds used when oracle timings are zero or for wall-time reservation)

Every persisted `DecisionReport` ends in one of three terminal states (`RESOLVED`, `UNRESOLVED`, or `INFEASIBLE`):

| Status | Meaning |
| --- | --- |
| `RESOLVED` | Objective-specific proof criterion is met using converged high-fidelity results (and trusted certified bounds where applicable). |
| `UNRESOLVED` | High-fidelity or wall-clock budget exhausted, or advisory mode (`verify_oracle` absent / partial), with remaining candidates that could still alter the decision listed in `unresolved_alternatives`. |
| `INFEASIBLE` | Every candidate in the pool has a **converged** high-fidelity solve and none satisfies all requirements. Non-converged solves never count as feasible and never prove infeasibility. |

> **Refusals (`REFUSED`):** `REFUSED` is not written as a `DecisionReport.status`. Invalid contracts or schemas, tampered contracts/receipts/briefs, load-case drift against `design_brief_3d.json`, missing workspace briefs for load-case-bound contracts, or requesting the benchmark-only `unverified_surrogate` policy on `design.select_candidate_3d` fail closed as capability refusals (`ok=False` / `DecisionContractError`) without persisting a report.

### Revision lineage, drift protection, and session status

- **Immutable revisions:** A workspace holds one `decision_contract_3d.json`. Changing a contract requires `replace: true` and a non-empty `change_reason`; the new contract increments `revision`, records `supersedes` (the prior RFC 8785 `contract_sha256`), and preserves lineage. Re-submitting an identical contract is idempotent.
- **Load-case drift protection:** When `design_brief_3d.json` exists in the workspace, `design.set_decision_contract_3d` binds `load_case_sha256` (via `load_case_digest`). Subsequent `design.select_candidate_3d` calls refuse if the brief's supports, loads, cycle counts, material, or safety-factor target have drifted, and also verify each workspace candidate's brief against `contract.load_case_sha256`.
- **Non-blocking session behavior:** `UNRESOLVED` is an honest terminal outcome, so an open `DecisionContract` never blocks `harness.complete()`. `session_status` surfaces both `last_decision_contract` and `last_decision_report`.

## 4. Multi-fidelity challenger allocation and incremental workflow

`design.select_candidate_3d` supports five selectable policies (plus `unverified_surrogate`, which is benchmark-only and refused in `design.select_candidate_3d`):

- `challenger_disagreement` (default)
- `top_k_model`
- `top_k_mid_fidelity`
- `ucb_conformal`
- `random`

### How `challenger_disagreement` allocates solves

When both model-surrogate (`MODEL_SURROGATE`) and mid-fidelity elastic FEM (`MID_FIDELITY_FEM`) estimates are available for `find_best` or `find_any_above_threshold`, `challenger_disagreement`:

1. Screens the pool with the model surrogate (or reads `results_3d/design_judgements.json`).
2. Runs mid-fidelity elastic screening on the highest-ranked model candidates up to the mid-fidelity cap while reserving wall-clock budget for high-fidelity verification.
3. Builds the high-fidelity verification queue (`B = max_high_fidelity_solves`):
   - For **`B = 1`**: verifies the mid-fidelity leader.
   - For **`B = 2`**: verifies the model leader and the mid-fidelity leader (or, if they are the same candidate, the biggest upward rank jump in the mid-fidelity top `mid_fidelity_top_k`, default `10`).
   - For **`B >= 3`**: anchors on the model leader and mid-fidelity leader, then interleaves the biggest upward rank jumps (`r_model − r_mid > 0` inside the mid-fidelity top `mid_fidelity_top_k`) every third tail slot up to `max(1, round(B · challenger_fraction))` (default `challenger_fraction = 1/3`), filling duplicates and remaining slots in mid-fidelity rank order.
4. For **`lightest_feasible`**, sorts candidates by `mass_g` (or `volume_cm3`) with consensus-feasible candidates first, mid-fidelity lightweight challengers (candidates mid-fidelity considers feasible or straddling when the model does not) next, then straddlers, while skipping any candidate whose size is greater than or equal to the best verified feasible size (`best_verified_value`).
5. When only a single screening fidelity is available, promotes straddlers with non-uniform uncertainty or band spread if `B >= 3`; if all bands share identical relative width (such as `JudgeBand`), it emits the note `uniform_band_no_disagreement_signal` and falls back cleanly to rank order.

### Incremental advisory loop

Because `design.select_candidate_3d` does not run 3D FEM solvers itself, it supports an incremental loop that hydrates `results_3d/decision_report_3d.json` (`use_prior_report: true`) without double-charging screening evaluations:

1. **Screen the pool:** Run `surrogate.judge_designs_3d` on your candidate folder, producing `results_3d/design_judgements.json`.
2. **Freeze the contract:** Call `design.set_decision_contract_3d` with `from_judgements: true` (or explicit `candidates`), `objective`, `objective_qoi`, `requirements`, and `max_high_fidelity_solves`.
3. **Ask what to solve next:** Call `design.select_candidate_3d`. When no high-fidelity results exist yet, it returns `status: "UNRESOLVED"`, `evidence_source: "none"`, and `recommended_next_verifications` ordered by the active policy.
4. **Run high-fidelity solves on the recommended designs:** Adopt each recommended candidate with `design.adopt_judged_design_3d`, then verify it with `certify.check_part_3d`, `multiphysics.solve_phase_field_fracture_3d`, or `multiphysics.solve_fatigue_life_3d` (see [Design brief and part check](design-brief-and-part-check.md) and [At which load does your part break?](breaking-load.md)).
5. **Update the decision report:** Re-run `design.select_candidate_3d` passing `workspace_verification_paths: {"<candidate_id>": "<relpath-to-part-dir-or-receipt>"}`. Prior model/mid-fidelity estimates and previously verified candidates are hydrated from `results_3d/decision_report_3d.json`, only newly verified candidates are charged against `max_high_fidelity_solves`, and `recommended_next_verifications` updates until `RESOLVED`, `INFEASIBLE`, or budget exhaustion.

```bash
# 1. Freeze a pool-level decision contract from design_judgements.json
formamech agent invoke design.set_decision_contract_3d --workspace ./study --args-json '{
  "workspace_dir": "brackets",
  "from_judgements": true,
  "objective": "find_any_above_threshold",
  "objective_qoi": "breaking_load_n",
  "requirements": [{"qoi": "breaking_load_n", "min": 85000}],
  "max_high_fidelity_solves": 6
}'

# 2. Rank and retrieve recommended_next_verifications
formamech agent invoke design.select_candidate_3d --workspace ./study --args-json '{
  "workspace_dir": "brackets",
  "policy": "challenger_disagreement"
}'

# 3. After solving recommended brackets, feed workspace receipts back in
formamech agent invoke design.select_candidate_3d --workspace ./study --args-json '{
  "workspace_dir": "brackets",
  "workspace_verification_paths": {
    "12_525": "study_3d_12_525",
    "14_107": "study_3d_14_107"
  }
}'
```

## 5. Dual evidence provenance and anti-forgery

`DecisionReport.evidence_source` records where high-fidelity verification came from:

| `evidence_source` | Meaning | How it is earned |
| --- | --- | --- |
| `workspace_receipts` | Every verified result came from cryptographically verified FormaMech workspace artifacts. | `load_workspace_verification_receipt()` recomputes the RFC 8785 `receipt_sha256` of `certification_3d/part_check.json`, `results_3d/breaking_load.json`, and/or `results_3d/fatigue_life.json`, verifies `brief_sha256` and `geometry_id` / `part.mesh_id` against `design_brief_3d.json`, and checks `load_case_sha256`. |
| `external_table` | Every verified result came from caller-supplied `high_fidelity_results` or `high_fidelity_results_path`. | Always forcibly stamped `external_table` (any caller-supplied `evidence_source` field is overwritten). Never usable to close a workspace `RequirementContract`. |
| `mixed` | Both `workspace_receipts` and `external_table` entries appear in `verified_results`. | Returned when some candidates are backed by verified workspace receipts and others by external tables. |
| `none` | No high-fidelity results recorded yet. | Initial advisory pass before any solver runs. |

When a workspace receipt is later provided for a candidate that was previously hydrated from an `external_table` entry (or a non-converged solve), `run_decision_engine()` upgrades that entry to `workspace_receipts` in place without consuming a second `max_high_fidelity_solves` slot.

## 6. Matched-wall-time decision-quality benchmarks

`piginot.benchmarks.decision_quality` and `design.benchmark_selection_policies` evaluate selection policies along two tracks, both stamped `experimental_validation_tier: "UNVALIDATED"`:

- **Track 1 — Exact Study 5 replay (`replay_study5_deepjeb()`):** Evaluates all `math.comb(45, n)` subset draws over the committed 45 DeepJEB brackets and replays the `85,000 N` threshold decision at `3` and `6` high-fidelity solves (`UNRESOLVED` at `3` solves with `12_525` at `82,391.7 N` and `6` remaining band straddlers; `RESOLVED` at `6` solves when `14_107` reaches `85,951.6 N`). The replay explicitly records `elastic_predictions_available: False` because the committed Study 5 summary JSON contains neural-operator estimates, conformal bands, and phase-field solver loads, but lacks per-bracket elastic FEM predictions.
- **Track 2 — Calibrated multi-fidelity pools (`generate_calibrated_mf_pools()` + `run_decision_quality_benchmark()`):** Simulates correlated model (`0.92 s`, 3.81 % median error) and mid-fidelity elastic FEM (`12.0 s`, 3.60 % median error) errors with rare `14_107`-style model under-prediction outliers (`outlier_rate = 0.08`), charging every screening evaluation honestly against matched wall-time budgets (`520.0 s`, `840.0 s`, `1320.0 s`). The benchmark includes `unverified_surrogate` (with `allow_unverified_policy=True` inside the benchmark harness only) to contrast its higher shortfall and false-pass exposure against verified fail-closed policies (`0.0 %` false-pass rate).

Run the standalone CLI benchmark script:

```bash
python scripts/studies_3d/study6_decision_quality.py --n-pools 40 --pool-size 30
```

At `--n-pools 40 --pool-size 30 --seed 0` (`find_best`, `error_correlation = 0.25`):

- At **`840.0 s`** wall-time budget (derived max `5` HF solves): `challenger_disagreement` reaches **`100.0 %`** winner capture and **`0.0000 %`** penalized mean shortfall (`4.00` HF + `12.00` mid-fidelity solves in `798.8 s`), compared to `top_k_model` at `97.5 %` capture and `0.0541 %` shortfall (`5.00` HF solves in `811.6 s`) — a **`+100.0 %`** shortfall reduction at `0.0 %` false-pass rate.
- At **`520.0 s`**, the benchmark-only `unverified_surrogate` baseline (0 HF solves) captures `80.0 %` of pool winners with `1.3787 %` penalized mean shortfall, whereas verified policies never report an unverified pick as `RESOLVED`.

You can also invoke the same benchmark directly inside a FormaMech workspace:

```bash
formamech agent invoke design.benchmark_selection_policies --workspace ./study --args-json '{
  "workspace_dir": "brackets",
  "mode": "both",
  "objective": "find_best",
  "n_pools": 40,
  "pool_size": 30,
  "wall_time_budgets_s": [520.0, 840.0, 1320.0]
}'
```

## 7. Scope and limits (ASME V&V 10)

- **Numerical evidence only:** `DecisionContract`, `DecisionReport`, and `DecisionQualityBenchmarkReport` carry `numerical_only: true` and `experimental_validation_tier: "UNVALIDATED"`. They verify agreement with the discrete high-fidelity solver only and never establish physical coupon validation.
- **Marginal bands never certify selection:** Conformal prediction intervals on `DesignJudge3D` are pointwise. Unless an interval carries `is_certified_bound: true` (for example from an admissible Tier 1.25 energy bound), it cannot rule out competing designs in `find_best`.
- **Non-converged solves are non-decisive:** A non-converged high-fidelity result (`converged: false`, or a phase-field/fatigue run that stopped before failure) never satisfies a feasibility requirement and never proves a pool `INFEASIBLE`.
- **Physical testing deferred:** `DecisionBudget.max_physical_tests` is reserved (`0` by default); automated scheduling of physical coupon tests is deferred to later releases alongside `validate.experimental_vv10`.
