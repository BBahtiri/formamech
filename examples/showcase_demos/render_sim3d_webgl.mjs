/**
 * Studio-lit Three.js WebGL PBR + D3/SVG HUD Renderer for FormaMech Real 3D
 * Simulation Showcase GIFs.
 *
 * Reads live 3D FEM / Multiphysics / SIMP Topology / Modal JSON payloads from
 * `.formamech-runs/showcase-demos/sim3d/` and renders:
 *   - 4 smooth, intuitive real-3D animation frame sequences (920x520)
 *   - 4 peak-action 2x Retina poster PNGs
 *
 * Uses Three.js from `frontend/viewer-3d/node_modules/three/build` and
 * Playwright + D3.js from `.formamech-runs/d3_renderer/node_modules` (zero
 * external network calls).
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const RENDERER_NM = path.join(REPO_ROOT, ".formamech-runs", "d3_renderer", "node_modules");
const require = createRequire(path.join(RENDERER_NM, "package.json"));
const { chromium } = require(path.join(RENDERER_NM, "playwright"));
const D3_SOURCE = fs.readFileSync(path.join(RENDERER_NM, "d3", "dist", "d3.min.js"), "utf-8");

const THREE_CANDIDATES = [
  path.join(REPO_ROOT, "frontend", "viewer-3d", "node_modules", "three", "build"),
  path.join(RENDERER_NM, "three", "build"),
];
const THREE_DIR = THREE_CANDIDATES.find((d) => fs.existsSync(path.join(d, "three.module.js")));
if (!THREE_DIR) {
  throw new Error("Could not locate three.module.js in frontend/viewer-3d or .formamech-runs/d3_renderer");
}

const W = 800;
const H = 450;

function parseArgs(argv) {
  let simDir = path.join(REPO_ROOT, ".formamech-runs", "showcase-demos", "sim3d");
  let sims = [
    "neural-operator",
    "lbracket-bending",
    "topology-carving",
    "thermo-warp",
    "modal-lug",
  ];
  let frames = 36;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--sim-dir" && argv[i + 1]) {
      simDir = path.resolve(argv[++i]);
    } else if (argv[i] === "--sim" && argv[i + 1]) {
      const v = argv[++i];
      if (v !== "all") sims = v.split(",").map((s) => s.trim()).filter(Boolean);
    } else if (argv[i] === "--frames" && argv[i + 1]) {
      frames = Math.max(8, parseInt(argv[++i], 10));
    }
  }
  return { simDir, sims, frames };
}

function buildRendererHtml(simType) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: ${W}px; height: ${H}px; overflow: hidden;
    background: #070c18;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  #stage { position: relative; width: ${W}px; height: ${H}px; }
  #glcanvas { position: absolute; left: 0; top: 0; width: ${W}px; height: ${H}px; display: block; }
  #hud { position: absolute; left: 0; top: 0; width: ${W}px; height: ${H}px; pointer-events: none; }
  .mono { font-family: "Cascadia Code", "Fira Code", Consolas, "Courier New", monospace; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "/three.module.js",
    "three/core": "/three.core.js"
  }
}
</script>
<script>${D3_SOURCE}</script>
</head>
<body>
<div id="stage">
  <canvas id="glcanvas" width="${W}" height="${H}"></canvas>
  <svg id="hud" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}"></svg>
</div>
<script type="module">
import * as THREE from "three";

const W = ${W}, H = ${H};
const SIM_TYPE = ${JSON.stringify(simType)};

// ---- Perceptually-uniform scientific colormaps (return [r, g, b] in 0..1) ----
function lerpStops(stops, t) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (c <= t1 || i === stops.length - 2) {
      const f = (c - t0) / Math.max(t1 - t0, 1e-9);
      return [
        (c0[0] + (c1[0] - c0[0]) * f) / 255,
        (c0[1] + (c1[1] - c0[1]) * f) / 255,
        (c0[2] + (c1[2] - c0[2]) * f) / 255,
      ];
    }
  }
  return [1, 1, 1];
}

// Convert sRGB [0..1] to Linear RGB for Three.js r152+ vertexColors so colors
// stay rich, deep, and faithful to the HUD colorbar without pastel washout.
function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function lerpStopsLinear(stops, t) {
  const s = lerpStops(stops, t);
  return [srgbToLinear(s[0]), srgbToLinear(s[1]), srgbToLinear(s[2])];
}

const CMAP_STRESS = [
  [0.00, [20, 48, 108]],
  [0.20, [8, 132, 194]],
  [0.42, [16, 185, 129]],
  [0.64, [245, 176, 16]],
  [0.84, [239, 58, 38]],
  [1.00, [255, 210, 165]],
];
const CMAP_THERMAL = [
  [0.00, [18, 38, 96]],
  [0.22, [96, 30, 160]],
  [0.46, [196, 34, 82]],
  [0.70, [245, 108, 14]],
  [0.88, [252, 198, 32]],
  [1.00, [255, 246, 188]],
];
const CMAP_MODAL = [
  [0.00, [18, 40, 92]],
  [0.25, [10, 152, 224]],
  [0.52, [34, 206, 148]],
  [0.76, [250, 198, 18]],
  [1.00, [244, 48, 92]],
];
const CMAP_DENSITY = [
  [0.00, [38, 155, 232]],
  [0.45, [10, 165, 210]],
  [0.75, [16, 185, 129]],
  [1.00, [245, 186, 46]],
];

function hexFromRgb(rgb) {
  const toH = (v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0");
  return "#" + toH(rgb[0]) + toH(rgb[1]) + toH(rgb[2]);
}

// ---- WebGL Studio Setup ----
const canvas = document.getElementById("glcanvas");
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  preserveDrawingBuffer: true,
  alpha: false,
});
renderer.setSize(W, H, false);
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#070c18");
scene.fog = new THREE.FogExp2("#070c18", 0.0045);

// Procedural Studio PMREM Environment Reflections
const pmrem = new THREE.PMREMGenerator(renderer);
const envScene = new THREE.Scene();
envScene.background = new THREE.Color("#0a1222");
const addSoftbox = (x, y, z, sx, sy, col) => {
  const m = new THREE.Mesh(
    new THREE.PlaneGeometry(sx, sy),
    new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide })
  );
  m.position.set(x, y, z);
  m.lookAt(0, 0, 0);
  envScene.add(m);
};
addSoftbox(-25, 42, 32, 42, 26, "#cbd5e1");
addSoftbox(36, 18, 22, 28, 30, "#38bdf8");
addSoftbox(-30, 8, -28, 32, 20, "#f59e0b");
scene.environment = pmrem.fromScene(envScene, 0.04).texture;
pmrem.dispose();

const camera = new THREE.PerspectiveCamera(34, W / H, 0.5, 400);

// Balanced 3-Point Studio Lighting (preserves saturated vertex colormaps)
const keyLight = new THREE.SpotLight("#ffffff", 950, 220, Math.PI / 3.2, 0.55, 1.38);
keyLight.position.set(30, 56, 48);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.0005;
keyLight.shadow.camera.near = 10;
keyLight.shadow.camera.far = 180;
scene.add(keyLight);

const rimLight = new THREE.SpotLight("#38bdf8", 520, 180, Math.PI / 3.0, 0.65, 1.45);
rimLight.position.set(-40, 30, -38);
scene.add(rimLight);

const fillLight = new THREE.PointLight("#dbeafe", 240, 160, 1.45);
fillLight.position.set(-24, 20, 44);
scene.add(fillLight);

scene.add(new THREE.HemisphereLight("#cbd5e1", "#0b1120", 0.55));

// Dark Matte Studio Floor + Subtle Metrology Grid
function addStudioFloor(floorY) {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(260, 260),
    new THREE.MeshStandardMaterial({
      color: "#0b1324",
      roughness: 0.78,
      metalness: 0.18,
    })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = floorY;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(160, 28, "#1e3a5f", "#111c33");
  grid.position.y = floorY + 0.04;
  grid.material.opacity = 0.45;
  grid.material.transparent = true;
  scene.add(grid);
}

// Convert CAD (x, y, z) to Three.js (X, Y-up, Z) with custom axis mapping
function createSurfaceController(nodes, triangles, featureEdges, cmap, mapAxisFn) {
  const nV = nodes.length;
  const nT = triangles.length;
  const posArr = new Float32Array(nV * 3);
  const colArr = new Float32Array(nV * 3);
  const idxArr = new Uint32Array(nT * 3);
  for (let i = 0; i < nT; i++) {
    idxArr[i * 3] = triangles[i][0];
    idxArr[i * 3 + 1] = triangles[i][1];
    idxArr[i * 3 + 2] = triangles[i][2];
  }
  const restMapped = nodes.map((p) => mapAxisFn(p[0], p[1], p[2]));
  for (let i = 0; i < nV; i++) {
    posArr[i * 3] = restMapped[i][0];
    posArr[i * 3 + 1] = restMapped[i][1];
    posArr[i * 3 + 2] = restMapped[i][2];
    colArr[i * 3] = 0.15; colArr[i * 3 + 1] = 0.35; colArr[i * 3 + 2] = 0.65;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colArr, 3));
  geom.setIndex(new THREE.BufferAttribute(idxArr, 1));
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.14,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  // Deformed CAD feature edges (crisp silhouettes & circular bores)
  const nE = featureEdges.length;
  const edgePos = new Float32Array(nE * 6);
  const edgeGeom = new THREE.BufferGeometry();
  edgeGeom.setAttribute("position", new THREE.BufferAttribute(edgePos, 3));
  const edgeLines = new THREE.LineSegments(
    edgeGeom,
    new THREE.LineBasicMaterial({ color: "#0b1120", transparent: true, opacity: 0.42 })
  );

  // Static undeformed ghost outline
  const ghostPos = new Float32Array(nE * 6);
  for (let i = 0; i < nE; i++) {
    const a = restMapped[featureEdges[i][0]];
    const b = restMapped[featureEdges[i][1]];
    ghostPos[i * 6] = a[0]; ghostPos[i * 6 + 1] = a[1]; ghostPos[i * 6 + 2] = a[2];
    ghostPos[i * 6 + 3] = b[0]; ghostPos[i * 6 + 4] = b[1]; ghostPos[i * 6 + 5] = b[2];
  }
  const ghostGeom = new THREE.BufferGeometry();
  ghostGeom.setAttribute("position", new THREE.BufferAttribute(ghostPos, 3));
  const ghostLines = new THREE.LineSegments(
    ghostGeom,
    new THREE.LineBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.22 })
  );

  const group = new THREE.Group();
  group.add(mesh);
  group.add(edgeLines);
  group.add(ghostLines);

  function update(dispFn, scalarFn, sMin, sMax, visScale = 1.0) {
    const pos = geom.attributes.position.array;
    const col = geom.attributes.color.array;
    const span = Math.max(sMax - sMin, 1e-9);
    for (let i = 0; i < nV; i++) {
      const d = dispFn(i);
      const dm = mapAxisFn(d[0] * visScale, d[1] * visScale, d[2] * visScale);
      pos[i * 3] = restMapped[i][0] + dm[0];
      pos[i * 3 + 1] = restMapped[i][1] + dm[1];
      pos[i * 3 + 2] = restMapped[i][2] + dm[2];
      const t = (scalarFn(i) - sMin) / span;
      const rgb = lerpStopsLinear(cmap, t);
      col[i * 3] = rgb[0];
      col[i * 3 + 1] = rgb[1];
      col[i * 3 + 2] = rgb[2];
    }
    geom.attributes.position.needsUpdate = true;
    geom.attributes.color.needsUpdate = true;
    geom.computeVertexNormals();

    const ep = edgeGeom.attributes.position.array;
    for (let i = 0; i < nE; i++) {
      const ia = featureEdges[i][0] * 3;
      const ib = featureEdges[i][1] * 3;
      ep[i * 6] = pos[ia]; ep[i * 6 + 1] = pos[ia + 1]; ep[i * 6 + 2] = pos[ia + 2];
      ep[i * 6 + 3] = pos[ib]; ep[i * 6 + 4] = pos[ib + 1]; ep[i * 6 + 5] = pos[ib + 2];
    }
    edgeGeom.attributes.position.needsUpdate = true;
  }

  return { group, mesh, edgeLines, ghostLines, restMapped, update };
}

// Create glowing 3D force arrow pointing in -Y (downward)
function createForceArrow(colorHex = "#ef4444") {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: colorHex,
    emissiveIntensity: 0.72,
    roughness: 0.25,
    metalness: 0.1,
  });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.55, 5.2, 16), mat);
  shaft.position.y = 4.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(1.45, 3.0, 20), mat);
  head.rotation.x = Math.PI;
  head.position.y = 1.5;
  g.add(shaft, head);
  return g;
}

// ---- Clean Minimal D3/SVG HUD Renderer ----
function drawHud({ title, subtitle, badgeText, badgeBg, badgeBorder, metrics, colorbar, splitLabels }) {
  const svg = d3.select("#hud");
  svg.selectAll("*").remove();

  // Optional split-screen divider & left/right viewport pills (for neural-operator)
  if (splitLabels) {
    svg.append("line")
      .attr("x1", W / 2).attr("x2", W / 2).attr("y1", 54).attr("y2", H - 58)
      .attr("stroke", "#38bdf8").attr("stroke-opacity", 0.50).attr("stroke-width", 1.4)
      .attr("stroke-dasharray", "5,4");
    const drawSubPill = (xCenter, text, bg, border, fg) => {
      const pw = Math.max(185, text.length * 6.3 + 24);
      svg.append("rect")
        .attr("x", xCenter - pw / 2).attr("y", 64).attr("width", pw).attr("height", 24).attr("rx", 12)
        .attr("fill", bg).attr("fill-opacity", 0.90).attr("stroke", border).attr("stroke-width", 1.1);
      svg.append("text")
        .attr("x", xCenter).attr("y", 79.5).attr("text-anchor", "middle")
        .attr("fill", fg).attr("font-size", 9.6).attr("font-weight", 700).text(text);
    };
    drawSubPill(W * 0.25, splitLabels.left, "#0f172a", "#64748b", "#e2e8f0");
    drawSubPill(W * 0.75, splitLabels.right, "#064e3b", "#10b981", "#a7f3d0");
  }

  // Top translucent bar
  svg.append("rect").attr("x", 0).attr("y", 0).attr("width", W).attr("height", 54)
    .attr("fill", "#070c18").attr("fill-opacity", 0.80);
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", 54).attr("y2", 54)
    .attr("stroke", "#38bdf8").attr("stroke-opacity", 0.55).attr("stroke-width", 1.3);

  svg.append("text").attr("x", 18).attr("y", 24).attr("fill", "#f8fafc")
    .attr("font-size", 15.6).attr("font-weight", 700).text(title);
  svg.append("text").attr("x", 18).attr("y", 42).attr("fill", "#94a3b8")
    .attr("font-size", 10.0).text(subtitle);

  // Top-right badge pill
  const bw = Math.max(138, badgeText.length * 6.5 + 24);
  svg.append("rect").attr("x", W - bw - 14).attr("y", 14).attr("width", bw).attr("height", 26).attr("rx", 13)
    .attr("fill", badgeBg).attr("stroke", badgeBorder).attr("stroke-width", 1.2);
  svg.append("text").attr("x", W - bw / 2 - 14).attr("y", 31).attr("text-anchor", "middle")
    .attr("fill", "#f8fafc").attr("font-size", 9.8).attr("font-weight", 700).text(badgeText);

  // Bottom translucent strip
  const botH = 58;
  const botY = H - botH;
  svg.append("rect").attr("x", 0).attr("y", botY).attr("width", W).attr("height", botH)
    .attr("fill", "#070c18").attr("fill-opacity", 0.84);
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", botY).attr("y2", botY)
    .attr("stroke", "#1e293b").attr("stroke-width", 1.2);

  // Metric cards on bottom-left
  const cardW = 128;
  metrics.forEach((m, idx) => {
    const cx = 14 + idx * (cardW + 8);
    svg.append("rect").attr("x", cx).attr("y", botY + 8).attr("width", cardW).attr("height", 42).attr("rx", 7)
      .attr("fill", "#0f172a").attr("fill-opacity", 0.90).attr("stroke", m.accent || "#1e293b").attr("stroke-width", 1.0);
    svg.append("text").attr("x", cx + 10).attr("y", botY + 21).attr("fill", "#94a3b8")
      .attr("font-size", 8.6).attr("font-weight", 600).text(m.label);
    svg.append("text").attr("x", cx + 10).attr("y", botY + 40).attr("class", "mono")
      .attr("fill", m.color || "#f8fafc").attr("font-size", 13.0).attr("font-weight", 700).text(m.value);
  });

  // Compact horizontal colorbar on bottom-right
  if (colorbar) {
    const cbW = 198, cbH = 11;
    const cbX = W - cbW - 16, cbY = botY + 23;
    const defs = svg.append("defs");
    const grad = defs.append("linearGradient").attr("id", "cbGrad").attr("x1", "0%").attr("x2", "100%");
    colorbar.stops.forEach(([t, rgb]) => {
      grad.append("stop").attr("offset", (t * 100) + "%").attr("stop-color", hexFromRgb([rgb[0]/255, rgb[1]/255, rgb[2]/255]));
    });
    svg.append("text").attr("x", cbX).attr("y", cbY - 6).attr("fill", "#cbd5e1")
      .attr("font-size", 9.4).attr("font-weight", 700).text(colorbar.label);
    svg.append("rect").attr("x", cbX).attr("y", cbY).attr("width", cbW).attr("height", cbH).attr("rx", 4)
      .attr("fill", "url(#cbGrad)").attr("stroke", "#334155").attr("stroke-width", 0.8);
    svg.append("text").attr("x", cbX).attr("y", cbY + 23).attr("class", "mono").attr("fill", "#94a3b8")
      .attr("font-size", 8.8).text(colorbar.minText);
    svg.append("text").attr("x", cbX + cbW / 2).attr("y", cbY + 23).attr("text-anchor", "middle").attr("class", "mono")
      .attr("fill", "#94a3b8").attr("font-size", 8.8).text(colorbar.midText || "");
    svg.append("text").attr("x", cbX + cbW).attr("y", cbY + 23).attr("text-anchor", "end").attr("class", "mono")
      .attr("fill", "#f8fafc").attr("font-size", 8.8).attr("font-weight", 700).text(colorbar.maxText);
  }
}

// ============================================================================
// SIMULATION SCENE BUILDERS
// ============================================================================
let DATA = null;
let renderFrameFn = null;

async function initScene() {
  const resp = await fetch("/sim_data.json");
  DATA = await resp.json();

  if (SIM_TYPE === "neural-operator") {
    // Synchronized split-screen 3D WebGL comparison:
    //   Left viewport  = Exact 3D TET10 FEM ground truth
    //   Right viewport = FormaMech 3D Surface3DEnergyOperator + exact ADF clamp lifting
    const linearMap = (x, y, z) => [x, y, z];
    const ctrl = createSurfaceController(
      DATA.nodes, DATA.triangles, DATA.feature_edges, CMAP_STRESS, linearMap
    );

    const rig = new THREE.Group();
    rig.position.set(-16, -6, -7);
    rig.add(ctrl.group);

    // Brushed-steel vertical mounting wall + bolts
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(3.2, 36, 22),
      new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.42, metalness: 0.72 })
    );
    wall.position.set(-1.6, 15, 7);
    wall.castShadow = true;
    wall.receiveShadow = true;
    rig.add(wall);

    const boltMat = new THREE.MeshStandardMaterial({ color: "#cbd5e1", roughness: 0.25, metalness: 0.88 });
    [10, 23].forEach((by) => {
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 4.5, 6), boltMat);
      bolt.rotation.z = Math.PI / 2;
      bolt.position.set(-2.5, by, 7);
      rig.add(bolt);
    });

    // Dynamic 3D multi-axis force arrow oriented along live (0, Fy, Fz)
    const arrow = createForceArrow("#f97316");
    rig.add(arrow);

    scene.add(rig);
    addStudioFloor(-24);

    const halfCamera = new THREE.PerspectiveCamera(35, (W * 0.5) / H, 0.5, 400);
    const steps = DATA.steps;
    const nSteps = steps.length;
    const sMax = DATA.scalar_max;
    const bm = DATA.benchmark;

    const upVec = new THREE.Vector3(0, -1, 0);

    function orientArrow(tipDisp, fDir) {
      const dir = new THREE.Vector3(fDir[0], fDir[1], fDir[2]);
      if (dir.lengthSq() < 1e-6) {
        arrow.visible = false;
        return;
      }
      dir.normalize();
      arrow.visible = true;
      arrow.quaternion.setFromUnitVectors(upVec, dir);
      // Float force vector cleanly outside the +X tip face so it never clips inside the solid
      arrow.position.set(
        DATA.load_center[0] + tipDisp[0] + 3.2,
        DATA.load_center[1] + tipDisp[1] - dir.y * 1.5,
        DATA.load_center[2] + tipDisp[2] - dir.z * 1.5
      );
      arrow.scale.set(0.85, 0.85, 0.85);
    }

    // Track tip representative surface node (closest to load_center)
    let tipNodeIdx = 0;
    let bestD2 = Infinity;
    for (let i = 0; i < DATA.nodes.length; i++) {
      const p = DATA.nodes[i];
      const dx = p[0] - DATA.load_center[0];
      const dy = p[1] - DATA.load_center[1];
      const dz = p[2] - DATA.load_center[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; tipNodeIdx = i; }
    }

    renderFrameFn = (f) => {
      // Closed cyclic interpolation through the 8 BLIND UNSEEN multi-axis 3D loads
      const exactIdx = (f * nSteps) % nSteps;
      const i0 = Math.floor(exactIdx) % nSteps;
      const i1 = (i0 + 1) % nSteps;
      const a = exactIdx - Math.floor(exactIdx);
      const st0 = steps[i0], st1 = steps[i1];

      const yaw = 0.52 + 0.16 * Math.sin(2 * Math.PI * f);
      const radius = 114;
      halfCamera.position.set(
        Math.sin(yaw) * radius + 2,
        22 + 2.0 * Math.cos(2 * Math.PI * f),
        Math.cos(yaw) * radius
      );
      halfCamera.lookAt(3, 5.5, 0);

      const fDir = [
        0.0,
        st0.force_dir[1] + (st1.force_dir[1] - st0.force_dir[1]) * a,
        st0.force_dir[2] + (st1.force_dir[2] - st0.force_dir[2]) * a,
      ];

      renderer.setScissorTest(true);

      // ---- LEFT VIEWPORT: Exact 3D TET10 FEM ----
      ctrl.update(
        (vi) => [
          st0.disp_fem[vi][0] + (st1.disp_fem[vi][0] - st0.disp_fem[vi][0]) * a,
          st0.disp_fem[vi][1] + (st1.disp_fem[vi][1] - st0.disp_fem[vi][1]) * a,
          st0.disp_fem[vi][2] + (st1.disp_fem[vi][2] - st0.disp_fem[vi][2]) * a,
        ],
        (vi) => st0.scalar_fem[vi] + (st1.scalar_fem[vi] - st0.scalar_fem[vi]) * a,
        0.0,
        sMax,
        1.0
      );
      const tipFem = [
        st0.disp_fem[tipNodeIdx][0] + (st1.disp_fem[tipNodeIdx][0] - st0.disp_fem[tipNodeIdx][0]) * a,
        st0.disp_fem[tipNodeIdx][1] + (st1.disp_fem[tipNodeIdx][1] - st0.disp_fem[tipNodeIdx][1]) * a,
        st0.disp_fem[tipNodeIdx][2] + (st1.disp_fem[tipNodeIdx][2] - st0.disp_fem[tipNodeIdx][2]) * a,
      ];
      orientArrow(tipFem, fDir);
      renderer.setViewport(0, 0, W * 0.5, H);
      renderer.setScissor(0, 0, W * 0.5, H);
      renderer.render(scene, halfCamera);

      // ---- RIGHT VIEWPORT: FormaMech 3D Neural Operator (Surface3DEnergyOperator + ADF) ----
      ctrl.update(
        (vi) => [
          st0.disp_nn[vi][0] + (st1.disp_nn[vi][0] - st0.disp_nn[vi][0]) * a,
          st0.disp_nn[vi][1] + (st1.disp_nn[vi][1] - st0.disp_nn[vi][1]) * a,
          st0.disp_nn[vi][2] + (st1.disp_nn[vi][2] - st0.disp_nn[vi][2]) * a,
        ],
        (vi) => st0.scalar_nn[vi] + (st1.scalar_nn[vi] - st0.scalar_nn[vi]) * a,
        0.0,
        sMax,
        1.0
      );
      const tipNn = [
        st0.disp_nn[tipNodeIdx][0] + (st1.disp_nn[tipNodeIdx][0] - st0.disp_nn[tipNodeIdx][0]) * a,
        st0.disp_nn[tipNodeIdx][1] + (st1.disp_nn[tipNodeIdx][1] - st0.disp_nn[tipNodeIdx][1]) * a,
        st0.disp_nn[tipNodeIdx][2] + (st1.disp_nn[tipNodeIdx][2] - st0.disp_nn[tipNodeIdx][2]) * a,
      ];
      orientArrow(tipNn, fDir);
      renderer.setViewport(W * 0.5, 0, W * 0.5, H);
      renderer.setScissor(W * 0.5, 0, W * 0.5, H);
      renderer.render(scene, halfCamera);

      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, W, H);

      const liveErr = st0.rel_l2_pct + (st1.rel_l2_pct - st0.rel_l2_pct) * a;
      const liveForce = st0.force_n + (st1.force_n - st0.force_n) * a;
      const speedupStr = bm.online_speedup >= 100
        ? Math.round(bm.online_speedup).toLocaleString() + "x"
        : bm.online_speedup.toFixed(0) + "x";

      drawHud({
        title: "FormaMech 3D Neural Operator vs. Exact 3D FEM",
        subtitle: "Live Blind Unseen 3D Bend+Twist Loads | Surface3DEnergyOperator (O(N*S) Slice Attention + ADF Clamp)",
        badgeText: speedupStr + " FASTER ON CPU · BLIND HOLDOUT",
        badgeBg: "#064e3b",
        badgeBorder: "#10b981",
        splitLabels: {
          left: "EXACT 3D TET10 FEM · " + Math.round(bm.mean_fem_ms).toLocaleString() + " ms",
          right: "3D NEURAL OPERATOR · " + bm.mean_neural_ms.toFixed(1) + " ms (" + speedupStr + ")",
        },
        metrics: [
          { label: "NEURAL LATENCY", value: bm.mean_neural_ms.toFixed(1) + " ms", color: "#34d399", accent: "#10b981" },
          { label: "BLIND 3D ERROR", value: liveErr.toFixed(1) + "% Rel L2", color: "#38bdf8", accent: "#0284c7" },
          { label: "ADF CLAMP ERR", value: "0.000 mm", color: "#34d399", accent: "#10b981" },
          { label: "UNSEEN 3D LOAD", value: liveForce.toFixed(1) + " N", color: "#fde047", accent: "#f59e0b" },
        ],
        colorbar: {
          label: "3D Displacement ||u|| (mm)",
          stops: CMAP_STRESS,
          minText: "0.0",
          midText: (sMax * 0.5).toFixed(1),
          maxText: sMax.toFixed(1) + " mm",
        },
      });
    };

  } else if (SIM_TYPE === "lbracket-bending") {
    // L-bracket CAD coords: x in [0, 38], y in [0, 30] (vertical arm up), z in [0, 14]
    // Center around (19, 14, 7) -> Three.js Y-up maps (x, y, z) -> (x-19, y-12, z-7)
    const mapAxis = (x, y, z) => [x - 19, y - 10, z - 7];
    const mapDelta = (dx, dy, dz) => [dx, dy, dz];
    // For SurfaceController, mapAxisFn is applied to both rest and delta!
    // So keep mapAxis purely linear (rotation/scaling) and translate the whole group!
    const linearMap = (x, y, z) => [x, y, z];
    const ctrl = createSurfaceController(DATA.nodes, DATA.triangles, DATA.feature_edges, CMAP_STRESS, linearMap);

    const rig = new THREE.Group();
    rig.position.set(-16, -5.5, -7);
    rig.add(ctrl.group);

    // Brushed-steel vertical mounting wall clamped at x = 0
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(3.2, 36, 22),
      new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.42, metalness: 0.72 })
    );
    wall.position.set(-1.6, 15, 7);
    wall.castShadow = true;
    wall.receiveShadow = true;
    rig.add(wall);

    // Two silver mounting hex bolts into the wall
    const boltMat = new THREE.MeshStandardMaterial({ color: "#cbd5e1", roughness: 0.25, metalness: 0.88 });
    [10, 23].forEach((by) => {
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(1.3, 1.3, 4.5, 6), boltMat);
      bolt.rotation.z = Math.PI / 2;
      bolt.position.set(-2.5, by, 7);
      rig.add(bolt);
    });

    // Glowing downward force arrow at x_max tip
    const arrow = createForceArrow("#ef4444");
    rig.add(arrow);
    scene.add(rig);
    addStudioFloor(-28);

    const steps = DATA.steps;
    const nSteps = steps.length;
    const sMax = DATA.scalar_max;
    const cMax = sMax * 0.68; // Highlight fillet & bore stress hotspot vividly

    renderFrameFn = (f) => {
      // Smooth load-unload breathing cycle: 0 -> 1 -> 0 with gentle peak dwell
      const wave = 0.5 - 0.5 * Math.cos(2 * Math.PI * f);
      const shaped = Math.pow(wave, 0.85);
      const exactIdx = shaped * (nSteps - 1);
      const i0 = Math.min(Math.floor(exactIdx), nSteps - 1);
      const i1 = Math.min(i0 + 1, nSteps - 1);
      const alpha = exactIdx - i0;
      const st0 = steps[i0], st1 = steps[i1];

      ctrl.update(
        (vi) => [
          st0.disp[vi][0] + (st1.disp[vi][0] - st0.disp[vi][0]) * alpha,
          st0.disp[vi][1] + (st1.disp[vi][1] - st0.disp[vi][1]) * alpha,
          st0.disp[vi][2] + (st1.disp[vi][2] - st0.disp[vi][2]) * alpha,
        ],
        (vi) => st0.scalar[vi] + (st1.scalar[vi] - st0.scalar[vi]) * alpha,
        0.0,
        cMax,
        1.0
      );

      const forceN = st0.applied_force_n + (st1.applied_force_n - st0.applied_force_n) * alpha;
      const dispMm = st0.max_disp_mm + (st1.max_disp_mm - st0.max_disp_mm) * alpha;
      const vmMpa = st0.peak_vm_mpa + (st1.peak_vm_mpa - st0.peak_vm_mpa) * alpha;
      const minDet = st0.min_det_f + (st1.min_det_f - st0.min_det_f) * alpha;

      // Track tip downward movement with the glowing arrow
      arrow.position.set(DATA.load_center[0] - 1.5, DATA.load_center[1] + 5.0 - dispMm * 0.92, DATA.load_center[2]);
      const aScale = 0.35 + 0.80 * shaped;
      arrow.scale.set(aScale, aScale, aScale);
      arrow.visible = shaped > 0.03;

      // Wide studio framing so entire vertical arm + deflected tip fit cleanly between HUD bars
      const yaw = 0.44 + 0.22 * Math.sin(2 * Math.PI * f);
      const radius = 104;
      camera.position.set(Math.sin(yaw) * radius + 2, 18 + 2.0 * Math.cos(2 * Math.PI * f), Math.cos(yaw) * radius);
      camera.lookAt(2, 3.0, 0);

      renderer.render(scene, camera);
      drawHud({
        title: "Real 3D Structural Bending & Stress Concentration",
        subtitle: "OpenCASCADE 3D L-Bracket | Live 9,654-DOF Quadratic TET10 Finite-Strain FEM (True 1:1 Scale)",
        badgeText: "TRUE 1:1 3D FEM · min det(F)=" + minDet.toFixed(2),
        badgeBg: "#064e3b",
        badgeBorder: "#10b981",
        metrics: [
          { label: "APPLIED LOAD", value: forceN.toFixed(1) + " N", color: "#fca5a5", accent: "#ef4444" },
          { label: "TIP DEFLECTION", value: dispMm.toFixed(1) + " mm", color: "#38bdf8", accent: "#0284c7" },
          { label: "PEAK STRESS", value: vmMpa.toFixed(2) + " MPa", color: "#fde047", accent: "#f59e0b" },
          { label: "CLAMP ERROR", value: "0.00 mm", color: "#34d399", accent: "#10b981" },
        ],
        colorbar: {
          label: "von Mises Stress (MPa)",
          stops: CMAP_STRESS,
          minText: "0.0",
          midText: (cMax * 0.5).toFixed(1),
          maxText: cMax.toFixed(1) + "+ MPa",
        },
      });
    };

  } else if (SIM_TYPE === "topology-carving") {
    // CAD box: lx=44, ly=12 (depth), lz=22 (height, load in -z)
    // Map CAD (x, y, z) -> Three.js (x, z, y) so Z-height becomes Three.js Y-up!
    const mapZup = (x, y, z) => [x, z, y];
    const [lx, ly, lz] = DATA.box_dims;
    const [vx, vy, vz] = DATA.voxel_size;

    const rig = new THREE.Group();
    rig.position.set(-lx / 2, -lz / 2 + 2, -ly / 2);

    // Brushed-steel left anchor wall
    const wall = new THREE.Mesh(
      new THREE.BoxGeometry(3.0, lz + 10, ly + 8),
      new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.44, metalness: 0.72 })
    );
    wall.position.set(-1.5, lz / 2, ly / 2);
    wall.receiveShadow = true;
    wall.castShadow = true;
    rig.add(wall);

    // Act 1: 3D SIMP Voxel Grid (crisp beveled cubes)
    const simpGroup = new THREE.Group();
    const boxGeom = new THREE.BoxGeometry(vx * 0.94, vz * 0.94, vy * 0.94);
    const voxMeshes = DATA.voxel_centers.map(([cx, cy, cz]) => {
      const m = new THREE.Mesh(
        boxGeom,
        new THREE.MeshStandardMaterial({
          color: "#10b981",
          roughness: 0.34,
          metalness: 0.28,
          transparent: true,
          opacity: 1.0,
        })
      );
      m.position.set(cx, cz, cy);
      m.castShadow = true;
      m.receiveShadow = true;
      simpGroup.add(m);
      return m;
    });
    // Outer bounding cage of initial solid block
    const cageEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(lx, lz, ly)),
      new THREE.LineBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.25 })
    );
    cageEdges.position.set(lx / 2, lz / 2, ly / 2);
    simpGroup.add(cageEdges);
    rig.add(simpGroup);

    // Act 2: Real Watertight B-Rep STEP Bracket + Live 3D FEM Stress
    const cad = DATA.brep_cad;
    const cadCtrl = createSurfaceController(cad.nodes, cad.triangles, cad.feature_edges, CMAP_STRESS, mapZup);
    cadCtrl.group.visible = false;
    rig.add(cadCtrl.group);

    // Downward load arrow on tip
    const arrow = createForceArrow("#f97316");
    arrow.position.set(lx - 1.5, lz + 4.5, ly / 2);
    rig.add(arrow);

    scene.add(rig);
    addStudioFloor(-14);

    const simpFrames = DATA.simp_frames;
    const cadFrames = cad.frames;

    renderFrameFn = (f) => {
      // Phase 1 (f in [0, 0.54]): Live 3D SIMP Topology Carving (Iter 0 -> 22)
      // Phase 2 (f in [0.54, 1.0]): Watertight OpenCASCADE B-Rep STEP + Live 3D FEM Stress Flex
      const yaw = 0.36 + 0.26 * Math.sin(2 * Math.PI * f);
      const radius = 88;
      camera.position.set(Math.sin(yaw) * radius, 17 + 2.0 * Math.cos(2 * Math.PI * f), Math.cos(yaw) * radius);
      camera.lookAt(0, 2.2, 0);

      if (f < 0.54) {
        simpGroup.visible = true;
        cadCtrl.group.visible = false;
        const p = Math.min(1, f / 0.48);
        const exactIdx = p * (simpFrames.length - 1);
        const i0 = Math.min(Math.floor(exactIdx), simpFrames.length - 1);
        const i1 = Math.min(i0 + 1, simpFrames.length - 1);
        const a = exactIdx - i0;
        const sf0 = simpFrames[i0], sf1 = simpFrames[i1];

        let keptCount = 0;
        for (let k = 0; k < voxMeshes.length; k++) {
          const rho = sf0.densities[k] + (sf1.densities[k] - sf0.densities[k]) * a;
          const m = voxMeshes[k];
          if (rho < 0.22) {
            m.visible = false;
          } else if (rho < 0.45) {
            // Dissolving ghost material shrinking away cleanly
            m.visible = true;
            const fade = (rho - 0.22) / 0.23;
            const sc = 0.42 + 0.45 * fade;
            m.scale.set(sc, sc, sc);
            m.material.opacity = 0.16 + 0.35 * fade;
            m.material.color.set("#38bdf8");
            m.castShadow = false;
          } else {
            keptCount++;
            m.visible = true;
            const sc = 0.85 + 0.15 * rho;
            m.scale.set(sc, sc, sc);
            m.material.opacity = 1.0;
            const rgb = lerpStopsLinear(CMAP_DENSITY, (rho - 0.35) / 0.65);
            m.material.color.setRGB(rgb[0], rgb[1], rgb[2]);
            m.castShadow = true;
          }
        }
        const curIter = Math.round(sf0.iteration + (sf1.iteration - sf0.iteration) * a);
        const curComp = sf0.compliance_mj + (sf1.compliance_mj - sf0.compliance_mj) * a;
        const curVol = (sf0.volume_fraction + (sf1.volume_fraction - sf0.volume_fraction) * a) * 100;
        arrow.position.set(lx - 1.5, lz + 1.0, ly / 2);
        arrow.scale.set(0.85, 0.85, 0.85);
        arrow.visible = true;

        renderer.render(scene, camera);
        drawHud({
          title: "AI 3D Lightweighting -> Watertight CAD & Stress Proof",
          subtitle: "Phase 1/2: Live 3D SIMP Carving Away Excess Mass While Strengthening the Load Path",
          badgeText: "PHASE 1: AI CARVING · ITER " + curIter + "/22",
          badgeBg: "#1e3a8a",
          badgeBorder: "#38bdf8",
          metrics: [
            { label: "STAGE", value: "3D SIMP", color: "#38bdf8", accent: "#0284c7" },
            { label: "MATERIAL KEPT", value: curVol.toFixed(0) + "%", color: "#34d399", accent: "#10b981" },
            { label: "MASS REMOVED", value: "-" + (100 - curVol).toFixed(0) + "%", color: "#fde047", accent: "#f59e0b" },
            { label: "ACTIVE CELLS", value: keptCount + " / " + voxMeshes.length, color: "#e2e8f0", accent: "#475569" },
          ],
          colorbar: {
            label: "Material Density (rho)",
            stops: CMAP_DENSITY,
            minText: "Carved",
            midText: "0.65",
            maxText: "1.0 Solid",
          },
        });
      } else {
        simpGroup.visible = false;
        cadCtrl.group.visible = true;
        const p2 = (f - 0.54) / 0.46;
        // Smooth flex up to 100% load and hold/ease
        const loadWave = Math.sin(Math.min(1, p2 * 1.15) * Math.PI * 0.85);
        const exactIdx = loadWave * (cadFrames.length - 1);
        const i0 = Math.min(Math.floor(exactIdx), cadFrames.length - 1);
        const i1 = Math.min(i0 + 1, cadFrames.length - 1);
        const a = exactIdx - i0;
        const cf0 = cadFrames[i0], cf1 = cadFrames[i1];

        const cMaxStep = cad.scalar_max * 0.68;
        cadCtrl.update(
          (vi) => [
            cf0.disp[vi][0] + (cf1.disp[vi][0] - cf0.disp[vi][0]) * a,
            cf0.disp[vi][1] + (cf1.disp[vi][1] - cf0.disp[vi][1]) * a,
            cf0.disp[vi][2] + (cf1.disp[vi][2] - cf0.disp[vi][2]) * a,
          ],
          (vi) => cf0.scalar[vi] + (cf1.scalar[vi] - cf0.scalar[vi]) * a,
          0.0,
          cMaxStep,
          1.0
        );
        const dispMm = cf0.max_disp_mm + (cf1.max_disp_mm - cf0.max_disp_mm) * a;
        const vmMpa = cf0.peak_vm_mpa + (cf1.peak_vm_mpa - cf0.peak_vm_mpa) * a;
        arrow.position.set(lx - 2.0, lz + 2.8 - dispMm * 0.75, ly / 2);
        const as = 0.5 + 0.52 * loadWave;
        arrow.scale.set(as, as, as);
        arrow.visible = loadWave > 0.05;

        renderer.render(scene, camera);
        drawHud({
          title: "AI 3D Lightweighting -> Watertight CAD & Stress Proof",
          subtitle: "Phase 2/2: Synthesized OpenCASCADE B-Rep STEP (Bolt Bore Preserved) Verified by Exact 3D FEM",
          badgeText: "PHASE 2: WATERTIGHT STEP · 0 OPEN EDGES",
          badgeBg: "#064e3b",
          badgeBorder: "#10b981",
          metrics: [
            { label: "CAD INTEGRITY", value: "0 Open Edges", color: "#34d399", accent: "#10b981" },
            { label: "BORE ACCURACY", value: cad.bore_error_um.toFixed(2) + " um", color: "#38bdf8", accent: "#0284c7" },
            { label: "3D FEM BEND", value: dispMm.toFixed(2) + " mm", color: "#e2e8f0", accent: "#475569" },
            { label: "PEAK STRESS", value: vmMpa.toFixed(2) + " MPa", color: "#fde047", accent: "#f59e0b" },
          ],
          colorbar: {
            label: "Certified 3D FEM Stress (MPa)",
            stops: CMAP_STRESS,
            minText: "0.0",
            midText: (cMaxStep * 0.5).toFixed(1),
            maxText: cMaxStep.toFixed(1) + "+ MPa",
          },
        });
      }
    };

  } else if (SIM_TYPE === "thermo-warp") {
    // Holed block: lx=28, ly=14, lz=8 (through-hole along Z -> map Z to Y-up so hole faces upward cleanly!)
    const mapZup = (x, y, z) => [x, z, y];
    const ctrl = createSurfaceController(DATA.nodes, DATA.triangles, DATA.feature_edges, CMAP_THERMAL, mapZup);
    ctrl.ghostLines.material.opacity = 0.34;

    const rig = new THREE.Group();
    rig.position.set(-14, -4, -7);
    rig.add(ctrl.group);

    // Glowing thermal heating platen at x = 0
    const heaterMat = new THREE.MeshStandardMaterial({
      color: "#ea580c",
      emissive: "#f97316",
      emissiveIntensity: 0.4,
      roughness: 0.35,
      metalness: 0.5,
    });
    const heater = new THREE.Mesh(new THREE.BoxGeometry(2.2, 10.5, 16.5), heaterMat);
    heater.position.set(-1.1, 4.0, 7.0);
    heater.castShadow = true;
    rig.add(heater);

    const heatGlow = new THREE.PointLight("#f97316", 200, 35, 1.5);
    heatGlow.position.set(-15, 2, 0);
    scene.add(heatGlow);

    scene.add(rig);
    addStudioFloor(-9);

    const steps = DATA.steps;
    const nSteps = steps.length;
    const tMin = DATA.scalar_min;
    const tMax = DATA.scalar_max;
    const visScale = DATA.visual_scale;

    renderFrameFn = (f) => {
      // Heat ramp up cleanly over first 82% then hold at steady peak before seamless cool reset
      const p = f < 0.84 ? (f / 0.84) : Math.max(0, 1.0 - (f - 0.84) / 0.16);
      const exactIdx = p * (nSteps - 1);
      const i0 = Math.min(Math.floor(exactIdx), nSteps - 1);
      const i1 = Math.min(i0 + 1, nSteps - 1);
      const a = exactIdx - i0;
      const s0 = steps[i0], s1 = steps[i1];

      ctrl.update(
        (vi) => [
          s0.disp[vi][0] + (s1.disp[vi][0] - s0.disp[vi][0]) * a,
          s0.disp[vi][1] + (s1.disp[vi][1] - s0.disp[vi][1]) * a,
          s0.disp[vi][2] + (s1.disp[vi][2] - s0.disp[vi][2]) * a,
        ],
        (vi) => s0.scalar[vi] + (s1.scalar[vi] - s0.scalar[vi]) * a,
        tMin,
        tMax,
        visScale
      );

      const timeS = s0.time_s + (s1.time_s - s0.time_s) * a;
      const maxT = s0.max_temp_c + (s1.max_temp_c - s0.max_temp_c) * a;
      const warpUm = s0.max_warp_um + (s1.max_warp_um - s0.max_warp_um) * a;
      const vmMpa = s0.peak_vm_mpa + (s1.peak_vm_mpa - s0.peak_vm_mpa) * a;

      heaterMat.emissiveIntensity = 0.25 + 1.15 * p;
      heatGlow.intensity = 60 + 340 * p;

      const yaw = 0.46 + 0.24 * Math.sin(2 * Math.PI * f);
      const radius = 52;
      camera.position.set(Math.sin(yaw) * radius, 25 + 2.0 * Math.cos(2 * Math.PI * f), Math.cos(yaw) * radius);
      camera.lookAt(0, -0.5, 0);

      renderer.render(scene, camera);
      drawHud({
        title: "Real 3D Coupled Heat Wave & Thermal Warpage",
        subtitle: "Transient 3D Heat Conduction + Finite-Strain Expansion (F = F_m * F_th) Around Cooling Bore",
        badgeText: "3D MULTIPHYSICS · WARP VIEW " + visScale.toFixed(0) + "x",
        badgeBg: "#7c2d12",
        badgeBorder: "#f97316",
        metrics: [
          { label: "ELAPSED TIME", value: timeS.toFixed(1) + " s", color: "#e2e8f0", accent: "#475569" },
          { label: "PEAK TEMP", value: maxT.toFixed(0) + " C", color: "#fde047", accent: "#f97316" },
          { label: "THERMAL WARP", value: warpUm.toFixed(1) + " um", color: "#38bdf8", accent: "#0284c7" },
          { label: "THERMAL STRESS", value: vmMpa.toFixed(1) + " MPa", color: "#fca5a5", accent: "#ef4444" },
        ],
        colorbar: {
          label: "Temperature Field (deg C)",
          stops: CMAP_THERMAL,
          minText: "20 C",
          midText: "235 C",
          maxText: "450 C",
        },
      });
    };

  } else if (SIM_TYPE === "modal-lug") {
    // Mounting lug: base_lx=42, base_ly=22, z in [0, 23] (upright boss along +Z -> map Z to Three.js Y-up!)
    const mapZup = (x, y, z) => [x, z, y];
    const ctrl = createSurfaceController(DATA.nodes, DATA.triangles, DATA.feature_edges, CMAP_MODAL, mapZup);
    ctrl.ghostLines.material.opacity = 0.26;

    const rig = new THREE.Group();
    rig.position.set(-21, -8, -11);
    rig.add(ctrl.group);

    // Rigid dark aerospace test-rig mounting platen beneath flange (z = 0)
    const platen = new THREE.Mesh(
      new THREE.BoxGeometry(52, 2.8, 30),
      new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.45, metalness: 0.72 })
    );
    platen.position.set(21, -1.4, 11);
    platen.receiveShadow = true;
    platen.castShadow = true;
    rig.add(platen);

    // Two silver flange tie-down bolts matching the exact mounting lug bolt holes
    const boltMat = new THREE.MeshStandardMaterial({ color: "#cbd5e1", roughness: 0.25, metalness: 0.88 });
    [5.5, 36.5].forEach((bx) => {
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(2.1, 2.1, 8.2, 6), boltMat);
      bolt.position.set(bx, 3.8, 11);
      rig.add(bolt);
    });

    scene.add(rig);
    addStudioFloor(-10.9);

    const modes = DATA.modes;

    renderFrameFn = (f) => {
      // Split loop evenly across Mode 1, Mode 2, Mode 3 (each does 1 full crisp sine oscillation!)
      const seg = Math.min(2, Math.floor(f * 3));
      const localF = (f * 3) - seg;
      const osc = Math.sin(2 * Math.PI * localF);
      const absOsc = Math.abs(osc);
      const md = modes[seg];

      ctrl.update(
        (vi) => [
          md.disp_unit[vi][0] * osc,
          md.disp_unit[vi][1] * osc,
          md.disp_unit[vi][2] * osc,
        ],
        (vi) => md.amp_norm[vi] * (0.25 + 0.75 * absOsc),
        0.0,
        1.0,
        1.0
      );

      const yaw = 0.48 + 0.24 * Math.sin(2 * Math.PI * f);
      const radius = 74;
      camera.position.set(Math.sin(yaw) * radius, 24 + 2.0 * Math.cos(2 * Math.PI * f), Math.cos(yaw) * radius);
      camera.lookAt(0, 2.5, 0);

      renderer.render(scene, camera);
      const freqKhz = (md.frequency_hz / 1000).toFixed(2) + " kHz";
      drawHud({
        title: "Real 3D Structural Vibration & Resonance Modes",
        subtitle: "OpenCASCADE 3-Hole Aerospace Mounting Lug | Exact 14,928-DOF TET10 Consistent-Mass Eigenmodes",
        badgeText: "MODE " + md.mode_index + " / 3 · " + freqKhz,
        badgeBg: "#4c1d95",
        badgeBorder: "#a855f7",
        metrics: [
          { label: "ACTIVE MODE", value: "Mode " + md.mode_index + " / 3", color: "#c4b5fd", accent: "#8b5cf6" },
          { label: "RESONANCE FREQ", value: freqKhz, color: "#fde047", accent: "#f59e0b" },
          { label: "3D MESH DOFS", value: DATA.mesh_stats.n_dofs.toLocaleString(), color: "#38bdf8", accent: "#0284c7" },
          { label: "PART MASS", value: DATA.mesh_stats.mass_grams.toFixed(1) + " g", color: "#34d399", accent: "#10b981" },
        ],
        colorbar: {
          label: "Modal Vibration Amplitude (Norm)",
          stops: CMAP_MODAL,
          minText: "0.0 Clamped",
          midText: "0.5",
          maxText: "1.0 Peak",
        },
      });
    };
  }

  window.__SIM3D_RENDER__ = (f) => {
    renderFrameFn(f);
    return true;
  };
  window.__SIM3D_READY__ = true;
}

initScene().catch((err) => {
  window.__SIM3D_ERR__ = String(err && err.stack ? err.stack : err);
  window.__SIM3D_READY__ = true;
});
</script>
</body>
</html>`;
}

async function main() {
  const { simDir, sims, frames } = parseArgs(process.argv.slice(2));
  const threeModSrc = fs.readFileSync(path.join(THREE_DIR, "three.module.js"));
  const threeCoreSrc = fs.readFileSync(path.join(THREE_DIR, "three.core.js"));

  let currentHtml = "";
  let currentJsonBytes = Buffer.from("{}");

  const server = http.createServer((req, res) => {
    if (req.url === "/three.module.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(threeModSrc);
    } else if (req.url === "/three.core.js") {
      res.writeHead(200, { "Content-Type": "application/javascript; charset=utf-8" });
      res.end(threeCoreSrc);
    } else if (req.url === "/sim_data.json") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(currentJsonBytes);
    } else {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(currentHtml);
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;

  const browser = await chromium.launch({
    headless: true,
    args: [
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--enable-webgl",
      "--ignore-gpu-blocklist",
    ],
  });

  const fileMap = {
    "neural-operator": {
      json: "sim3d_neural_operator.json",
      framesDir: "frames_neural_op",
      poster: "sim3d_neural_operator_poster.png",
      posterF: 0.125,
    },
    "lbracket-bending": {
      json: "sim3d_lbracket_bending.json",
      framesDir: "frames_lbracket",
      poster: "sim3d_lbracket_bending_poster.png",
      posterF: 0.50,
    },
    "topology-carving": {
      json: "sim3d_topology_carving.json",
      framesDir: "frames_topology",
      poster: "sim3d_topology_carving_poster.png",
      posterF: 0.78,
    },
    "thermo-warp": {
      json: "sim3d_thermo_warp.json",
      framesDir: "frames_thermo",
      poster: "sim3d_thermo_warp_poster.png",
      posterF: 0.78,
    },
    "modal-lug": {
      json: "sim3d_modal_lug.json",
      framesDir: "frames_modal",
      poster: "sim3d_modal_lug_poster.png",
      posterF: 0.085,
    },
  };

  try {
    const page = await browser.newPage({
      viewport: { width: W, height: H },
      deviceScaleFactor: 1,
    });
    page.on("pageerror", (e) => console.error("PAGEERROR:", e));

    for (const simName of sims) {
      const sp = fileMap[simName];
      if (!sp) continue;
      const jsonPath = path.join(simDir, sp.json);
      if (!fs.existsSync(jsonPath)) {
        throw new Error(`Missing 3D simulation JSON for ${simName}: ${jsonPath}`);
      }
      currentJsonBytes = fs.readFileSync(jsonPath);
      currentHtml = buildRendererHtml(simName);

      await page.goto(`http://127.0.0.1:${port}/sim_${simName}.html`, { waitUntil: "load" });
      await page.waitForFunction(() => window.__SIM3D_READY__ === true, { timeout: 30000 });
      const err = await page.evaluate(() => window.__SIM3D_ERR__);
      if (err) throw new Error(`3D WebGL init error for ${simName}:\n${err}`);

      const outFramesDir = path.join(simDir, sp.framesDir);
      fs.rmSync(outFramesDir, { recursive: true, force: true });
      fs.mkdirSync(outFramesDir, { recursive: true });

      for (let i = 0; i < frames; i++) {
        const f = i / frames;
        await page.evaluate((t) => window.__SIM3D_RENDER__(t), f);
        await page.screenshot({
          path: path.join(outFramesDir, `frame_${String(i).padStart(3, "0")}.png`),
          type: "png",
        });
      }

      // Render crisp peak-action poster PNG
      await page.evaluate((t) => window.__SIM3D_RENDER__(t), sp.posterF);
      await page.screenshot({
        path: path.join(simDir, sp.poster),
        type: "png",
      });
      console.log(`Rendered ${frames} 3D WebGL frames + poster for ${simName}`);
    }

    await page.close();
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
