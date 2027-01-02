# As-built specimen digital twins

Nominal CAD checks verify an idealised geometry that never leaves the screen. Real
printed, cast, or machined parts differ from their CAD files through wall-thickness
underbuild or overbuild, warping, surface roughness, and internal porosity. FormaMech
v0.9 links each physical serial number's inspection scan to its nominal 3D workspace
through three lazily registered harness capabilities and the Study 8 benchmark CLI:

- `validate.inspect_as_built_specimen_3d` — ingests a volumetric CT scan, STL surface,
  or point cloud, rigidly registers it to the nominal tetrahedral mesh, extracts 3D
  internal pores (failing closed on surface-only scans), evaluates immersed
  linear-elastic stiffness redistribution and relative Murakami defect criticality,
  audits saved nominal receipts, and optionally updates the specimen twin ledger.
- `validate.get_specimen_twin_record` — loads and cryptographically verifies
  `specimens/<serial_number>/specimen_twin.json`, and optionally appends a physical
  coupon test event while preserving the single-specimen `UNVALIDATED` cap.
- `governance.run_as_built_benchmark` — runs the built-in synthetic cantilever CT
  whole-specimen stiffness and matched-group relative fatigue-criticality ranking
  benchmark and writes a signed report to `benchmarks/as_built_benchmark.json`.

## Supported scan formats and surface-only observability

| Format | Modality | Metadata requirements | Internal pores observable? |
| --- | --- | --- | --- |
| `.npz` | `ct_volume` | Must contain keys `volume` and `voxel_size_mm` (optional `origin_mm`, `threshold`, `is_binary`, `invert_intensity`). | Yes |
| `.npy` | `ct_volume` or `point_cloud` | 3D arrays require a JSON sidecar (`<stem>.json` or `metadata_path`) with `voxel_size_mm`. 2D `(N, 3)` arrays load as point clouds. | Only for 3D CT arrays |
| `.raw` | `ct_volume` | Requires a JSON sidecar (`<stem>.json` or `metadata_path`) with `shape`, `dtype`, and `voxel_size_mm` (optional `origin_mm`, `threshold`, `is_binary`, `invert_intensity`). | Yes |
| `.stl` | `stl_surface` | Requires `unit` (`mm`, `cm`, or `m`, default `mm`). | No (`NOT_OBSERVABLE_FROM_SURFACE_SCAN`) |
| `.csv` | `point_cloud` | Headers `(x_mm, y_mm, z_mm)` or `(x, y, z)` scaled by `unit`. | No (`NOT_OBSERVABLE_FROM_SURFACE_SCAN`) |

Surface-only scans (`stl_surface`, `point_cloud`) never report zero internal pores.
Instead, `pore_analysis.internal_inspection_available` is `false` and
`pore_analysis.status` is `"NOT_OBSERVABLE_FROM_SURFACE_SCAN"` with an explicit warning
that volumetric CT is required.

## Registration, deviations, and 3D pore extraction

1. **Rigid alignment (`x_cad = R @ x_scan + t`):** aligns the extracted scan surface
   (isosurface voxels for CT, mesh vertices/middles for STL, coordinates for point
   clouds) to the nominal CAD surface via proper-rotation principal-axes initialisation
   and trimmed ICP. Refuses scans that exceed `max_registration_rms_mm` or fall below
   `min_surface_coverage`.
2. **Per-face signed deviations:** aggregates mean signed deviation, 95th-percentile
   absolute deviation, max underbuild, max overbuild, and coverage fraction for each
   nominal semantic face tag.
3. **3D internal pores:** identifies enclosed void components using 6-connectivity
   inside the nominal solid envelope, automatically excluding deliberate CAD cavities
   and reporting centroid, voxel count, volume, equivalent diameter, bounding box,
   sphericity, projected area, Murakami $\sqrt{\text{area}}$, distance to surface,
   surface-connected and near-surface flags, and nearest nominal face tag.
4. **Sensitivity sweeps:** runs a 3-point intensity threshold sweep (`threshold - delta`,
   `threshold`, `threshold + delta`) on continuous CT volumes, or 1-voxel binary
   erosion/dilation sensitivity when `binary_morph_sensitivity` is `true`.

## Immersed stiffness, homogenization laws, and fixture compliance

Elements of the nominal tetrahedral mesh receive solid fractions $\rho_e \in [0, 1]$
from cropped CT voxel binning (or 15-point interior barycentric sampling for large
crops), closed-STL cell fill fractions, or surface-deviation underbuild on boundary
elements. Stiffness scale factors are conservatively capped at $\rho_e \le 1.0$ and
$s_e \le 1.0$ so unverified overbuild never inflates stiffness above nominal.

Three homogenization laws map $\rho_e$ to element stiffness scale $s_e$ (floored at
`stiffness_floor`, default `1e-3`):

| Law | Formula | Notes |
| --- | --- | --- |
| `mori_tanaka` (default) | $\rho_e / (1 + c(\nu)(1 - \rho_e))$ | Spherical-void Mori-Tanaka baseline with $c(\nu) = \frac{3(1-\nu)(9+5\nu)}{2(7-5\nu)}$. |
| `gibson_ashby` | $\rho_e^p$ | Power law with `gibson_ashby_exponent` $p \in [1.0, 4.0]$ (default `2.0`). |
| `linear_void` | $\rho_e$ | Linear void-fraction scaling. |

Whole-specimen stiffness is evaluated via immersed `LinearPart` assembly as
$|F_{\text{net}}|^2 / (2U)$ across the nominal load cases. Unilateral `pin: true` hole
loads are refused fail-closed before solving. Note that
`as_built_macro_peak_von_mises_mpa` is homogenized macro element stress
($s_e \, \mathbb{C} : \varepsilon$), not sub-element ligament or pore-root peak stress,
and receipt projection ratios (`alpha_sigma`, `alpha_u`) are conservatively clamped at
`>= 1.0`.

### Series fixture-compliance separation

Measured load-frame stiffness $k_{\text{meas}}$ includes test-fixture compliance in
series with the specimen:

$$\frac{1}{k_{\text{spec}}} = \frac{1}{k_{\text{meas}}} - \frac{1}{k_{\text{fix}}}$$

In single-specimen inspections, supplying `fixture_stiffness_n_per_mm` (and optional
`fixture_stiffness_std_n_per_mm`) records the stated `fixture_spec` in the call response
metadata without altering the canonical `as_built_report.json` schema. In cohort
validation (`evaluate_stiffness_validation` / `study8_as_built_specimens.py`), fixture
compliance is calibrated strictly from `CALIBRATION` specimens only and applied to
blind `VALIDATION_HOLDOUT` specimens.

## Relative Murakami criticality ranking (not absolute fatigue life)

Pores and surface-underbuild sites are ranked by a relative Murakami stress-intensity
proxy $K_{\text{proxy}} = Y \sigma_1^+ \sqrt{\pi \sqrt{\text{area}} \cdot 10^{-3}}$
(alongside a von Mises proxy $K_{\text{vm}}$ for screening compressive or shear
defects).

> **Epistemic boundary:** FormaMech v0.9 reports **relative defect-criticality
> ranking only**. `absolute_fatigue_life_claimed` is always `false` and
> `cycles_to_failure_predicted` is always `null`. Simple fracture and fatigue-life
> proxies carry large model error on real hardware — for example, aluminium lug test
> lives came out 8 to 14 times short of simple crack-growth lower bounds.

## Nominal receipt applicability audit

When saved nominal artifacts exist in the workspace, `validate.inspect_as_built_specimen_3d`
records their SHA-256 digests before reading and checks hash integrity, binding to the
current `geometry_id` / `brief_sha256` / `load_case_sha256`, surface deviations,
stiffness drop, threshold sensitivity, high-stress pores ($\ge 50\%$ of nominal peak
von Mises), and safety-factor margin erosion:

- `certification_3d/part_check.json`
- `certification_3d/load_envelope.json`
- `certification_3d/failure_regression_cases.json`
- `requirement_contract_3d.json`

Each artifact (and the overall report) receives one of four verdicts:
`STILL_APPLICABLE`, `RESCAN_RECOMMENDED`, `RESOLVE_REQUIRED`, or `REFUSED`. Tampered,
malformed, mismatched, or unregistered reports always resolve to `REFUSED`.

## Specimen twin ledger (`specimen_twin.json`)

Serial numbers are validated against `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z` (rejecting
`..`, `/`, and `\`) before constructing `specimens/<serial_number>/` paths. Each
ledger is an append-only, SHA-256 hash-chained JSON log linking:

- `registered_nominal`
- `inspection_scan`
- `stiffness_evaluation`
- `fatigue_criticality_ranking`
- `receipt_invalidation`
- `physical_test` (appended via `validate.get_specimen_twin_record`)

Single-specimen ledgers remain strictly capped at `experimental_validation_tier:
"UNVALIDATED"` under ASME V&V 10 even after physical coupon test events are appended.

## Harness and CLI usage

```python
from piginot.harness import FormaMechAgentHarness, HarnessBudget

harness = FormaMechAgentHarness("./project", budget=HarnessBudget(max_fem_solves=16))

insp = harness.invoke(
    "validate.inspect_as_built_specimen_3d",
    {
        "workspace_dir": "study_3d",
        "serial_number": "SN-001",
        "scan_path": "scans/sn001.npz",
        "homogenization_law": "mori_tanaka",
        "fixture_stiffness_n_per_mm": 5000.0,
        "manufacturing_metadata": {"build_id": "B-42"},
    },
)
assert insp.ok and insp.result is not None
print(insp.result["overall_status"], insp.result["report_path"])

ledger = harness.invoke(
    "validate.get_specimen_twin_record",
    {
        "workspace_dir": "study_3d",
        "serial_number": "SN-001",
        "record_physical_test": {
            "role": "VALIDATION_HOLDOUT",
            "measured_stiffness_n_per_mm": 1200.0,
            "measurement_std_n_per_mm": 10.0,
            "fixture_stiffness_n_per_mm": 5000.0,
            "notes": "Quasi-static stiffness coupon test",
        },
    },
)
assert ledger.ok and ledger.result["verified"] is True

bench = harness.invoke(
    "governance.run_as_built_benchmark",
    {"output_dir": "benchmarks", "n_specimens": 8, "seed": 0},
)
assert (
    bench.ok and bench.result["claim"]["experimental_validation_tier"] == "UNVALIDATED"
)
```

Equivalent CLI invocations:

```bash
formamech agent invoke validate.inspect_as_built_specimen_3d \
  --workspace ./project \
  --args-json '{"serial_number":"SN-001","scan_path":"scans/sn001.npz"}'

formamech agent invoke validate.get_specimen_twin_record \
  --workspace ./project \
  --args-json '{"serial_number":"SN-001"}'

formamech agent invoke governance.run_as_built_benchmark \
  --workspace ./project \
  --args-json '{"output_dir":"benchmarks","n_specimens":8,"seed":0}'
```

## Study 8 benchmark CLI and real-data manifest schemas

`scripts/studies_3d/study8_as_built_specimens.py` supports three modes:

```bash
# Built-in synthetic cantilever CT benchmark (always UNVALIDATED)
python scripts/studies_3d/study8_as_built_specimens.py \
  --mode synthetic --n-specimens 8 --homogenization-law mori_tanaka --seed 0 \
  --output benchmarks/study8_synthetic.json

# Track 1: Whole-specimen stiffness validation (Hannover graded-lattice protocol)
python scripts/studies_3d/study8_as_built_specimens.py \
  --mode hannover --manifest path/to/hannover_manifest.json \
  --output benchmarks/study8_hannover.json

# Track 2: Matched-group fatigue-criticality ranking (Blankenhagen 316L protocol)
python scripts/studies_3d/study8_as_built_specimens.py \
  --mode fatigue-316l --manifest path/to/fatigue_316l_manifest.json \
  --output benchmarks/study8_fatigue_316l.json
```

### Track 1 manifest (`formamech.as-built-stiffness-manifest-v1`)

```json
{
  "schema": "formamech.as-built-stiffness-manifest-v1",
  "dataset_name": "hannover-graded-lattice",
  "is_synthetic_only": false,
  "youngs_modulus_mpa": 110000.0,
  "poisson_ratio": 0.34,
  "density_g_per_cm3": 4.43,
  "homogenization_law": "mori_tanaka",
  "coverage_factor_k": 2.0,
  "fixture_spec": null,
  "specimens": [
    {
      "serial_number": "LAT-01",
      "role": "CALIBRATION",
      "workspace_dir": "nominal_ws",
      "scan_path": "scans/LAT-01.npz",
      "modality": "ct_volume",
      "unit": "mm",
      "measured_stiffness_n_per_mm": 1820.0,
      "measurement_std_n_per_mm": 18.0,
      "u_num_n_per_mm": 12.0,
      "metadata": {"cell_type": "graded"}
    }
  ]
}
```

Paths inside `specimens[]` resolve relative to the manifest directory. Optional per-entry
keys include `metadata_path`, `youngs_modulus_mpa`, `poisson_ratio`,
`density_g_per_cm3`, `homogenization_law`, `initial_rotation`, `initial_translation_mm`,
`threshold`, `threshold_delta`, `thresholds` (length 3), and `principal_load_axis`.
Duplicate serial numbers or matching measurement hashes across `CALIBRATION` and
`VALIDATION_HOLDOUT` are refused to prevent data leakage.

### Track 2 manifest (`formamech.as-built-fatigue-manifest-v1`)

```json
{
  "schema": "formamech.as-built-fatigue-manifest-v1",
  "dataset_name": "blankenhagen-316l",
  "is_synthetic_only": false,
  "youngs_modulus_mpa": 195000.0,
  "poisson_ratio": 0.30,
  "density_g_per_cm3": 8.00,
  "homogenization_law": "mori_tanaka",
  "top_k_worst": 2,
  "specimens": [
    {
      "serial_number": "SS316L-01",
      "condition_group": "stress_250MPa_R0.1",
      "workspace_dir": "nominal_ws",
      "scan_path": "scans/SS316L-01.raw",
      "metadata_path": "scans/SS316L-01.json",
      "modality": "ct_volume",
      "unit": "mm",
      "observed_cycles_to_failure": 145000.0,
      "runout": false
    }
  ]
}
```

Runouts (`"runout": true`) are excluded from Spearman, Kendall, concordance-index, and
top-k-worst recall calculations. Each active `condition_group` requires at least 3
non-runout specimens; Murakami criticality ranking is compared directly against bulk
porosity within each matched condition group. Both manifest modes require volumetric CT
scans with observable internal porosity.

## ASME V&V 10 epistemic boundaries

- Single-specimen inspections, single-specimen ledgers, and synthetic benchmarks
  (`is_synthetic_only: true`) are unconditionally capped at
  `experimental_validation_tier: "UNVALIDATED"` and `passed_vv10: false`.
- Promotion to `HOLDOUT_EXPERIMENTALLY_VALIDATED` requires a non-synthetic cohort
  (`is_synthetic_only: false`), at least 2 blind `VALIDATION_HOLDOUT` specimens, a
  valid calibration or stated fixture-compliance basis, zero calibration/holdout
  leakage, and worst-case comparison error satisfying $E_i \le k \, u_{\text{val},i}$
  (default coverage factor $k = 2$, where $u_{\text{val},i}$ combines numerical,
  threshold-segmentation, and fixture-corrected experimental uncertainties).
- `absolute_fatigue_life_claimed` is always `false` and `cycles_to_failure_predicted`
  is always `null` across all reports, ledgers, and benchmarks.
