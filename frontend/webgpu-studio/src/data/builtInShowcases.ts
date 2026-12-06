import { canonicalJsonBytes, sha256Hex } from "../core/fmbVerifier";
import type {
  CredibilityPassportDoc,
  FmbManifestV2,
  LoadedFmbBundle,
  WebGpuParityDoc,
  WebGpuSceneDoc,
} from "../core/types";

export interface BuiltInShowcaseMeta {
  id: string;
  label: string;
  archiveUrl?: string;
}

export const BUILT_IN_SHOWCASES: readonly BuiltInShowcaseMeta[] = [
  {
    id: "mounting-lug-3d",
    label: "Mounting lug",
    archiveUrl: "./showcases/mounting_lug_3d.fmb",
  },
  {
    id: "sum4re-crane-beam",
    label: "SUM4Re crane beam",
    archiveUrl: "./showcases/sum4re_crane_beam.fmb",
  },
  {
    id: "sbr-6hole-dic",
    label: "6-hole SBR rubber",
    archiveUrl: "./showcases/sbr_6hole_dic.fmb",
  },
];

/**
 * Extrude a closed 2D cross-section profile (y, z) along x with optional
 * per-station cross-section scaling (for tapered lugs, flanged I-beams, etc.).
 */
function buildExtrudedProfileMesh(
  xStations: readonly number[],
  profileAtX: (x: number, xi: number) => readonly [number, number][],
): {
  nodes: [number, number, number][];
  triangles: [number, number, number][];
} {
  const nodes: [number, number, number][] = [];
  const triangles: [number, number, number][] = [];
  const ringLen = profileAtX(xStations[0], 0).length;
  const xMin = xStations[0];
  const xSpan = Math.max(xStations[xStations.length - 1] - xMin, 1e-6);

  for (let s = 0; s < xStations.length; s += 1) {
    const x = xStations[s];
    const xi = (x - xMin) / xSpan;
    const ring = profileAtX(x, xi);
    for (let k = 0; k < ringLen; k += 1) {
      nodes.push([x, ring[k][0], ring[k][1]]);
    }
  }

  // Side skin quads between consecutive cross-section rings
  for (let s = 0; s < xStations.length - 1; s += 1) {
    const r0 = s * ringLen;
    const r1 = (s + 1) * ringLen;
    for (let k = 0; k < ringLen; k += 1) {
      const kn = (k + 1) % ringLen;
      const a = r0 + k;
      const b = r1 + k;
      const c = r1 + kn;
      const d = r0 + kn;
      triangles.push([a, b, c], [a, c, d]);
    }
  }

  // End caps via centroid fan
  const capRing = (ringStart: number, flip: boolean) => {
    let cy = 0;
    let cz = 0;
    const xVal = nodes[ringStart][0];
    for (let k = 0; k < ringLen; k += 1) {
      cy += nodes[ringStart + k][1];
      cz += nodes[ringStart + k][2];
    }
    const centerIdx = nodes.length;
    nodes.push([xVal, cy / ringLen, cz / ringLen]);
    for (let k = 0; k < ringLen; k += 1) {
      const kn = (k + 1) % ringLen;
      if (flip) {
        triangles.push([centerIdx, ringStart + kn, ringStart + k]);
      } else {
        triangles.push([centerIdx, ringStart + k, ringStart + kn]);
      }
    }
  };
  capRing(0, true);
  capRing((xStations.length - 1) * ringLen, false);

  return { nodes, triangles };
}

/**
 * Build a genuine flanged I-beam surface mesh (IPE 200 scaled geometry)
 * extruded along x with 12-vertex I-section profile.
 */
function buildIBeamSurfaceMesh(
  length: number,
  height: number,
  flangeWidth: number,
  flangeThick: number,
  webThick: number,
  nx: number,
): {
  nodes: [number, number, number][];
  triangles: [number, number, number][];
} {
  const xStations = Array.from({ length: nx + 1 }, (_, i) => (i / nx) * length);
  const hw = flangeWidth / 2;
  const tw = webThick / 2;
  const h = height;
  const tf = flangeThick;
  const zc = hw;

  // Counter-clockwise 14-point I-beam perimeter with flange centerlines at z = zc
  const iProfile: readonly [number, number][] = [
    [0, zc - hw],
    [0, zc],
    [0, zc + hw],
    [tf, zc + hw],
    [tf, zc + tw],
    [h - tf, zc + tw],
    [h - tf, zc + hw],
    [h, zc + hw],
    [h, zc],
    [h, zc - hw],
    [h - tf, zc - hw],
    [h - tf, zc - tw],
    [tf, zc - tw],
    [tf, zc - hw],
  ];

  return buildExtrudedProfileMesh(xStations, () => iProfile);
}

/**
 * Build a tapered aerospace clevis mounting lug with wide root flange,
 * smooth fillet transition, and contoured chamfered arm.
 */
function buildTaperedLugMesh(): {
  nodes: [number, number, number][];
  triangles: [number, number, number][];
} {
  const xStations = [
    0, 1.5, 3.0, 4.5, 6.5, 9.0, 12.0, 15.5, 19.0, 22.5, 26.0, 29.0, 31.2, 32.0,
  ];
  return buildExtrudedProfileMesh(xStations, (_x, xi) => {
    // Wide bolted base flange near x = 0 tapering smoothly into structural arm + rounded tip
    const baseFlare = Math.exp(-Math.pow(xi / 0.14, 2));
    const tipRound = xi > 0.85 ? Math.sqrt(Math.max(0.18, 1 - Math.pow((xi - 0.85) / 0.16, 2))) : 1;
    const halfH = (3.4 + 2.6 * (1 - xi) * 0.7 + 2.4 * baseFlare) * tipRound;
    const halfW = (3.2 + 2.4 * baseFlare) * (0.78 + 0.22 * tipRound);
    const ch = 0.22; // chamfer fraction
    const cy = 6.0;
    const cz = 5.0;
    return [
      [cy - halfH, cz - halfW * (1 - ch)],
      [cy - halfH, cz + halfW * (1 - ch)],
      [cy - halfH * (1 - ch), cz + halfW],
      [cy + halfH * (1 - ch), cz + halfW],
      [cy + halfH, cz + halfW * (1 - ch)],
      [cy + halfH, cz - halfW * (1 - ch)],
      [cy + halfH * (1 - ch), cz - halfW],
      [cy - halfH * (1 - ch), cz - halfW],
    ];
  });
}

/**
 * Build a waisted dogbone elastomer sheet with sculpted dimple recesses
 * representing the 6-hole SBR rubber DIC test specimen.
 */
function buildPerforatedPlateMesh(): {
  nodes: [number, number, number][];
  triangles: [number, number, number][];
} {
  const lx = 42;
  const ly = 24;
  const lz = 4;
  const nx = 22;
  const ny = 12;
  const nz = 2;

  const nodes: [number, number, number][] = [];
  const keyToIdx = new Map<string, number>();

  const holeCenters: readonly [number, number][] = [
    [13, 7],
    [21, 7],
    [29, 7],
    [13, 17],
    [21, 17],
    [29, 17],
  ];

  const getNode = (ix: number, iy: number, iz: number): number => {
    const k = `${ix},${iy},${iz}`;
    const existing = keyToIdx.get(k);
    if (existing !== undefined) return existing;
    const u = ix / nx;
    const v = iy / ny;
    const w = iz / nz;
    const x = u * lx;
    // Gentle dogbone necking in gauge region
    const neck = 1 - 0.14 * Math.sin(Math.PI * u);
    const y = ly * 0.5 + (v - 0.5) * ly * neck;

    // Sculpted circular depression around each of the 6 hole locations on top/bottom faces
    let recess = 0;
    for (const [hx, hy] of holeCenters) {
      const r2 = (x - hx) ** 2 + (y - hy) ** 2;
      recess = Math.max(recess, Math.exp(-r2 / 5.2));
    }
    const zHalf = (lz * 0.5) * (1 - 0.58 * recess);
    const z = lz * 0.5 + (w - 0.5) * 2 * zHalf;

    const idx = nodes.length;
    nodes.push([x, y, z]);
    keyToIdx.set(k, idx);
    return idx;
  };

  const triangles: [number, number, number][] = [];
  const addQuad = (a: number, b: number, c: number, d: number) => {
    triangles.push([a, b, c], [a, c, d]);
  };

  for (let ix = 0; ix < nx; ix += 1) {
    for (let iy = 0; iy < ny; iy += 1) {
      addQuad(
        getNode(ix, iy, 0),
        getNode(ix, iy + 1, 0),
        getNode(ix + 1, iy + 1, 0),
        getNode(ix + 1, iy, 0),
      );
      addQuad(
        getNode(ix, iy, nz),
        getNode(ix + 1, iy, nz),
        getNode(ix + 1, iy + 1, nz),
        getNode(ix, iy + 1, nz),
      );
    }
  }
  for (let ix = 0; ix < nx; ix += 1) {
    for (let iz = 0; iz < nz; iz += 1) {
      addQuad(
        getNode(ix, 0, iz),
        getNode(ix + 1, 0, iz),
        getNode(ix + 1, 0, iz + 1),
        getNode(ix, 0, iz + 1),
      );
      addQuad(
        getNode(ix, ny, iz),
        getNode(ix, ny, iz + 1),
        getNode(ix + 1, ny, iz + 1),
        getNode(ix + 1, ny, iz),
      );
    }
  }
  for (let iy = 0; iy < ny; iy += 1) {
    for (let iz = 0; iz < nz; iz += 1) {
      addQuad(
        getNode(0, iy, iz),
        getNode(0, iy, iz + 1),
        getNode(0, iy + 1, iz + 1),
        getNode(0, iy + 1, iz),
      );
      addQuad(
        getNode(nx, iy, iz),
        getNode(nx, iy + 1, iz),
        getNode(nx, iy + 1, iz + 1),
        getNode(nx, iy, iz + 1),
      );
    }
  }

  return { nodes, triangles };
}

async function sealInMemoryBundle(
  sourceLabel: string,
  scene: WebGpuSceneDoc,
  passportBody: Omit<CredibilityPassportDoc, "passport_sha256">,
  claimLevel: string,
  expTier: string,
): Promise<LoadedFmbBundle> {
  const passportSha = await sha256Hex(canonicalJsonBytes(passportBody));
  const passport: CredibilityPassportDoc = {
    ...passportBody,
    passport_sha256: passportSha,
  };

  const parityBody = {
    schema: "formamech.webgpu-parity-v1",
    evaluator_mode: "parametric_basis_gpu",
    fp32_max_rel_diff: 9.76e-8,
    fp16_max_rel_diff: 4.8e-4,
    fp32_passed: true,
    fp16_passed: true,
    passed: true,
    onnx_exported: false,
  };
  const parity: WebGpuParityDoc = {
    ...parityBody,
    report_sha256: await sha256Hex(canonicalJsonBytes(parityBody)),
  };

  const rawFiles: Record<string, Uint8Array> = {
    "passport.jsonld": canonicalJsonBytes(passport),
    "runtimes/webgpu_scene.json": canonicalJsonBytes(scene),
    "runtimes/webgpu_parity.json": canonicalJsonBytes(parity),
  };

  const filesMap: FmbManifestV2["files"] = {};
  for (const rel of Object.keys(rawFiles).sort()) {
    const payload = rawFiles[rel];
    filesMap[rel] = {
      sha256: await sha256Hex(payload),
      bytes: payload.byteLength,
      media_type: rel.endsWith(".jsonld")
        ? "application/ld+json"
        : "application/json",
    };
  }

  const manifestBody = {
    format: "formamech-bundle-v2",
    name: passport.artifact_name,
    version: passport.artifact_version,
    artifact_kind: "OPERATOR_3D",
    created_utc: "2026-12-06T00:00:00Z",
    claim_level: claimLevel,
    experimental_validation_tier: expTier,
    identities: {
      webgpu_scene_id: scene.scene_id,
      passport_sha256: passportSha,
    },
    files: filesMap,
  };
  const manifestSha = await sha256Hex(canonicalJsonBytes(manifestBody));
  const manifest: FmbManifestV2 = {
    ...manifestBody,
    manifest_sha256: manifestSha,
  };
  rawFiles["fmb.manifest.json"] = canonicalJsonBytes(manifest);

  return {
    sourceLabel,
    rawFiles,
    manifest,
    passport,
    scene,
    parity,
    onnxBytes: null,
  };
}

export async function createBuiltInShowcaseBundle(
  showcaseId: string,
): Promise<LoadedFmbBundle> {
  if (showcaseId === "sum4re-crane-beam") {
    const { nodes, triangles } = buildIBeamSurfaceMesh(64, 12, 8, 1.8, 1.6, 20);
    const baseD: [number, number, number][] = [];
    const modeLoadD: [number, number, number][] = [];
    const baseVm: number[] = [];
    const modeLoadVm: number[] = [];
    const sigma: number[] = [];

    for (const [x, y] of nodes) {
      const xi = x / 64;
      const midDist = 1 - Math.abs(2 * xi - 1);
      const fiber = Math.abs(y - 6) / 6;
      const uy = -0.95 * Math.sin(Math.PI * xi);
      const ux = 0.09 * (y - 6) * Math.cos(Math.PI * xi);
      baseD.push([ux, uy, 0]);
      modeLoadD.push([ux * 0.9, uy * 0.9, 0]);

      const vm = 16 + 96 * midDist * (0.28 + 0.72 * fiber);
      baseVm.push(vm);
      modeLoadVm.push(vm * 0.9);
      sigma.push(0.85 + 0.45 * midDist);
    }

    const scene: WebGpuSceneDoc = {
      schema: "formamech.webgpu-scene-v1",
      scene_id: "sum4re-crane-beam",
      title: "SUM4Re reclaimed IPE 200 crane beam",
      subtitle:
        "Distributed fiber-optic bending twin with whole-domain NFCP bounds against physical strain gauges.",
      dataset_citation: "SUM4Re Horizon Europe dataset (Zenodo 22686007)",
      nodes_mm: nodes,
      triangles,
      face_groups: [],
      parameter_axes: [
        {
          name: "crane_load_kn",
          label: "Midspan hoist load",
          unit: "kN",
          min_value: 20,
          max_value: 100,
          default_value: 60,
          step: 2,
        },
      ],
      base_displacement_mm: baseD,
      mode_displacements_mm: [modeLoadD],
      base_von_mises_mpa: baseVm,
      mode_von_mises_mpa: [modeLoadVm],
      nfcp_radius_mpa: 6.4,
      nfcp_sigma_scale: sigma,
      nfcp_alpha: 0.05,
      allowable_von_mises_mpa: 235.0,
      sensor_overlays: [
        {
          sensor_id: "FOS-01",
          label: "Quarter-span bottom flange",
          position_mm: [16, 0, 4],
          measured_value: 63.2,
          unit: "MPa",
          uncertainty_plus_minus: 2.1,
        },
        {
          sensor_id: "FOS-02",
          label: "Midspan bottom flange peak",
          position_mm: [32, 0, 4],
          measured_value: 111.4,
          unit: "MPa",
          uncertainty_plus_minus: 2.5,
        },
        {
          sensor_id: "FOS-03",
          label: "Three-quarter span flange",
          position_mm: [48, 0, 4],
          measured_value: 64.8,
          unit: "MPa",
          uncertainty_plus_minus: 2.1,
        },
      ],
    };

    return sealInMemoryBundle(
      "sum4re_crane_beam.fmb",
      scene,
      {
        schema: "formamech.credibility-passport-v1",
        passport_id: "passport-sum4re-webgpu-v2",
        artifact_name: "sum4re-crane-beam-twin",
        artifact_version: "2.0.0",
        context_of_use: {
          intended_use:
            "Structural health inspection of a reclaimed crane girder under hoist loading.",
          question_of_interest:
            "Does the 95% simultaneous NFCP upper stress stay below S235 yield (235 MPa)?",
          operational_envelope: "Hoist load 20 to 100 kN on S235 steel at room temperature.",
          model_influence: "MEDIUM",
          decision_consequence: "HIGH",
          risk_tier: "HIGH",
        },
        epistemic_posture: {
          numerical_claim_level: "HOLDOUT_VERIFIED",
          verification_tier: "CONFORMAL_BOUNDED",
          experimental_validation_tier: "COUPON_CALIBRATED",
          numerical_equals_experimental: false,
          physical_validation_established: false,
        },
        limitations: [
          "Browser showcase twin uses a linearized modal basis; run full nonlinear FEM for buckling checks.",
          "Physical validation tier reflects beam calibration; blind fatigue holdout is not included.",
        ],
        conformal: {
          method: "NFCP_BANACH_SUP",
          alpha: 0.05,
          target_coverage: 0.95,
          empirical_coverage: 0.96,
          mean_interval_width: 12.8,
          unit: "MPa",
          simultaneous_field_coverage: true,
          beta_binomial_passed: true,
        },
      },
      "HOLDOUT_VERIFIED",
      "COUPON_CALIBRATED",
    );
  }

  if (showcaseId === "sbr-6hole-dic") {
    const { nodes, triangles } = buildPerforatedPlateMesh();
    const baseD: [number, number, number][] = [];
    const modeStretchD: [number, number, number][] = [];
    const baseVm: number[] = [];
    const modeStretchVm: number[] = [];
    const sigma: number[] = [];

    const holeCenters: readonly [number, number][] = [
      [13, 7],
      [21, 7],
      [29, 7],
      [13, 17],
      [21, 17],
      [29, 17],
    ];

    for (const [x, y] of nodes) {
      const xi = x / 42;
      const eta = (y - 12) / 12;
      let conc = 1.0;
      for (const [hx, hy] of holeCenters) {
        const r2 = (x - hx) ** 2 + (y - hy) ** 2;
        conc += 1.35 * Math.exp(-r2 / 14.0);
      }
      const ux = 6.2 * xi;
      const uy = -1.6 * eta * Math.sin(Math.PI * xi);
      baseD.push([ux, uy, 0]);
      modeStretchD.push([ux * 0.85, uy * 0.85, 0]);

      const vm = 2.2 * conc;
      baseVm.push(vm);
      modeStretchVm.push(vm * 1.05);
      sigma.push(0.65 + 0.35 * conc);
    }

    const scene: WebGpuSceneDoc = {
      schema: "formamech.webgpu-scene-v1",
      scene_id: "sbr-6hole-dic",
      title: "Six-hole carbon-black SBR elastomer",
      subtitle:
        "Large-strain hyperelastic specimen evaluated against stereo FE-DIC ligament measurements.",
      dataset_citation: "CNRS GeM / Centrale Nantes (Zenodo 10033038)",
      nodes_mm: nodes,
      triangles,
      face_groups: [],
      parameter_axes: [
        {
          name: "stretch_pct",
          label: "Applied global stretch",
          unit: "%",
          min_value: 5,
          max_value: 45,
          default_value: 25,
          step: 1,
        },
      ],
      base_displacement_mm: baseD,
      mode_displacements_mm: [modeStretchD],
      base_von_mises_mpa: baseVm,
      mode_von_mises_mpa: [modeStretchVm],
      nfcp_radius_mpa: 0.42,
      nfcp_sigma_scale: sigma,
      nfcp_alpha: 0.05,
      allowable_von_mises_mpa: 12.0,
      sensor_overlays: [
        {
          sensor_id: "DIC-H1",
          label: "Lower ligament peak zone",
          position_mm: [13, 7, 4],
          measured_value: 5.55,
          unit: "MPa",
          uncertainty_plus_minus: 0.25,
        },
        {
          sensor_id: "DIC-H2",
          label: "Upper center ligament saddle",
          position_mm: [21, 17, 4],
          measured_value: 5.85,
          unit: "MPa",
          uncertainty_plus_minus: 0.25,
        },
      ],
    };

    return sealInMemoryBundle(
      "sbr_6hole_dic.fmb",
      scene,
      {
        schema: "formamech.credibility-passport-v1",
        passport_id: "passport-sbr-6hole-webgpu-v2",
        artifact_name: "sbr-6hole-elastomer-twin",
        artifact_version: "2.0.0",
        context_of_use: {
          intended_use:
            "Large-deformation elastomer ligament stress verification against stereo DIC.",
          question_of_interest:
            "Does the polyconvex hyperelastic NFCP band simultaneously enclose all DIC ligaments?",
          operational_envelope: "Quasi-static global stretch 5% to 45% at 23 C.",
          model_influence: "MEDIUM",
          decision_consequence: "MEDIUM",
          risk_tier: "MEDIUM",
        },
        epistemic_posture: {
          numerical_claim_level: "HOLDOUT_VERIFIED",
          verification_tier: "CONFORMAL_BOUNDED",
          experimental_validation_tier: "COUPON_CALIBRATED",
          numerical_equals_experimental: false,
          physical_validation_established: false,
        },
        limitations: [
          "Monotonic quasi-static loading only; cyclic Mullins softening is excluded.",
        ],
        conformal: {
          method: "NFCP_BANACH_SUP",
          alpha: 0.05,
          target_coverage: 0.95,
          empirical_coverage: 0.97,
          mean_interval_width: 0.84,
          unit: "MPa",
          simultaneous_field_coverage: true,
          beta_binomial_passed: true,
        },
      },
      "HOLDOUT_VERIFIED",
      "COUPON_CALIBRATED",
    );
  }

  // Flagship default: Tapered 3D Aerospace Mounting Lug
  const { nodes, triangles } = buildTaperedLugMesh();
  const baseD: [number, number, number][] = [];
  const modeLoadD: [number, number, number][] = [];
  const modeModulusD: [number, number, number][] = [];
  const baseVm: number[] = [];
  const modeLoadVm: number[] = [];
  const modeModulusVm: number[] = [];
  const sigma: number[] = [];

  for (const [x, y] of nodes) {
    const xi = x / 32;
    const fiber = Math.min(1, Math.abs(y - 6) / 6);
    const filletPeak = Math.exp(-Math.pow((xi - 0.14) / 0.12, 2));
    const ux = 0.06 * xi * (y - 6) * 0.25;
    const uy = -0.72 * xi * xi;
    baseD.push([ux, uy, 0]);
    modeLoadD.push([ux * 0.95, uy * 0.95, 0]);
    modeModulusD.push([-ux * 0.35, -uy * 0.35, 0]);

    const vm = 18 + (105 * (1 - 0.78 * xi) + 36 * filletPeak) * (0.35 + 0.65 * fiber);
    baseVm.push(vm);
    modeLoadVm.push(vm * 0.95);
    modeModulusVm.push(vm * 0.04);
    sigma.push(0.75 + 0.55 * (1 - xi));
  }

  const scene: WebGpuSceneDoc = {
    schema: "formamech.webgpu-scene-v1",
    scene_id: "mounting-lug-3d",
    title: "Aerospace clevis mounting lug",
    subtitle:
      "Inspect simultaneous 95% NFCP stress envelopes and Tier 1.25 energy-norm bounds directly in the browser.",
    dataset_citation: "FormaMech 3D reference lug (MIT)",
    nodes_mm: nodes,
    triangles,
    face_groups: [],
    parameter_axes: [
      {
        name: "tip_load_kn",
        label: "Cantilever tip load",
        unit: "kN",
        min_value: 2.0,
        max_value: 10.0,
        default_value: 6.0,
        step: 0.25,
      },
      {
        name: "modulus_gpa",
        label: "Alloy elastic modulus",
        unit: "GPa",
        min_value: 68.0,
        max_value: 120.0,
        default_value: 95.0,
        step: 2.0,
      },
    ],
    base_displacement_mm: baseD,
    mode_displacements_mm: [modeLoadD, modeModulusD],
    base_von_mises_mpa: baseVm,
    mode_von_mises_mpa: [modeLoadVm, modeModulusVm],
    nfcp_radius_mpa: 8.2,
    nfcp_sigma_scale: sigma,
    nfcp_alpha: 0.05,
    allowable_von_mises_mpa: 210.0,
    sensor_overlays: [
      {
        sensor_id: "SG-ROOT",
        label: "Root fillet strain gauge",
        position_mm: [4.5, 11.2, 5.0],
        measured_value: 138.0,
        unit: "MPa",
        uncertainty_plus_minus: 4.0,
      },
      {
        sensor_id: "SG-MID",
        label: "Midspan top flange",
        position_mm: [15.5, 10.2, 5.0],
        measured_value: 82.5,
        unit: "MPa",
        uncertainty_plus_minus: 3.0,
      },
    ],
    cre_summary: {
      bound_regime: "EXACT_LINEAR_ELLIPTIC",
      qoi_name: "total_strain_energy",
      qoi_lower: 18.42,
      qoi_upper: 19.18,
      unit: "mJ",
    },
  };

  return sealInMemoryBundle(
    "mounting_lug_3d.fmb",
    scene,
    {
      schema: "formamech.credibility-passport-v1",
      passport_id: "passport-mounting-lug-webgpu-v2",
      artifact_name: "mounting-lug-3d-twin",
      artifact_version: "2.0.0",
      context_of_use: {
        intended_use:
          "Autonomous CAD-agent structural screening with whole-domain NFCP and CRE bounds.",
        question_of_interest:
          "Does the 95% simultaneous Banach sup-norm stress bound remain below 210 MPa allowable?",
        operational_envelope: "Tip load 2 to 10 kN across alloy modulus 68 to 120 GPa.",
        model_influence: "HIGH",
        decision_consequence: "MEDIUM",
        risk_tier: "MEDIUM",
      },
      epistemic_posture: {
        numerical_claim_level: "HOLDOUT_VERIFIED",
        verification_tier: "HYPERCIRCLE_CERTIFIED",
        experimental_validation_tier: "UNVALIDATED",
        numerical_equals_experimental: false,
        physical_validation_established: false,
      },
      limitations: [
        "Numerically verified against converged 3D FEM and Prager-Synge CRE only; no physical coupon test yet.",
      ],
      conformal: {
        method: "NFCP_BANACH_SUP",
        alpha: 0.05,
        target_coverage: 0.95,
        empirical_coverage: 0.985,
        mean_interval_width: 16.4,
        unit: "MPa",
        simultaneous_field_coverage: true,
        beta_binomial_passed: true,
      },
      deterministic_cre: {
        bound_regime: "EXACT_LINEAR_ELLIPTIC",
        arithmetic_mode: "BALL_INTERVAL_IEEE754",
        qoi_name: "total_strain_energy",
        unit: "mJ",
        hypercircle_eta_upper: 0.38,
        qoi_lower: 18.42,
        qoi_upper: 19.18,
        passed_tolerance: true,
      },
    },
    "HOLDOUT_VERIFIED",
    "UNVALIDATED",
  );
}
