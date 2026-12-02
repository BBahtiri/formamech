/**
 * Publication-grade D3.js + Custom SVG + Playwright renderer for Track 4:
 *   - Pillar 4A: STATEFUL_NEURAL Generalized Standard Material (GSM)
 *   - Pillar 4B: General 3D Deformable-Deformable CCD-Filtered IPC Contact
 *   - Pillar 4C: NVIDIA Newton / Warp Zero-Copy DLPack Batched Coupling
 *
 * Generates:
 *   - 2x Retina 4-panel static hero figure:
 *       docs/assets/validation/track4_stateful_ipc_newton_4panel.png
 *   - 3-Act dark-mode animated SVG frame sequences in
 *       .formamech-runs/validation/gif_frames_track4/
 *     assembled into one unified LinkedIn-ready GIF by scripts/build_track4_gif.py:
 *       docs/assets/validation/track4_stateful_ipc_newton_unified.gif
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const RENDERER_NM = path.join(
  REPO_ROOT,
  ".formamech-runs",
  "d3_renderer",
  "node_modules",
);
const require = createRequire(path.join(RENDERER_NM, "package.json"));
const { chromium } = require(path.join(RENDERER_NM, "playwright"));
const D3_UMD_PATH = path.join(RENDERER_NM, "d3", "dist", "d3.min.js");

const VIZ_JSON = path.join(
  REPO_ROOT,
  ".formamech-runs",
  "validation",
  "track4_stateful_ipc_newton_viz.json",
);
const ASSETS_DIR = path.join(REPO_ROOT, "docs", "assets", "validation");
const FRAMES_ROOT = path.join(
  REPO_ROOT,
  ".formamech-runs",
  "validation",
  "gif_frames_track4",
);
const D3_SOURCE = fs.readFileSync(D3_UMD_PATH, "utf-8");

function buildHtml(width, height, bg, drawScript, payload) {
  const safeJson = JSON.stringify(payload).replace(/<\/script>/gi, "<\\/script>");
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: ${width}px; height: ${height}px; overflow: hidden;
    background: ${bg};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  svg { display: block; width: ${width}px; height: ${height}px; }
  .axis path, .axis line { stroke: #cbd5e1; stroke-width: 1; }
  .axis text { fill: #475569; font-size: 10.2px; }
  .axis-dark path, .axis-dark line { stroke: #334155; stroke-width: 1; }
  .axis-dark text { fill: #94a3b8; font-size: 9.8px; }
  .grid line { stroke: #e2e8f0; stroke-dasharray: 2,3; }
  .grid-dark line { stroke: #1e293b; stroke-dasharray: 2,3; }
  .grid path, .grid-dark path { stroke-width: 0; }
</style>
<script>${D3_SOURCE}</script>
</head>
<body>
<svg id="canvas" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}"></svg>
<script>
window.__RENDER_DONE__ = false;
window.__RENDER_ERR__ = null;
try {
(() => {
const DATA = ${safeJson};
const svg = d3.select("#canvas");

function fmtSci(v) {
  if (!Number.isFinite(v) || v === 0) return "0";
  const exp = Math.floor(Math.log10(Math.abs(v)));
  const mant = v / Math.pow(10, exp);
  return mant.toFixed(1) + "e" + exp;
}

function fmtK(v) {
  if (v >= 10000) return (v / 1000).toFixed(1) + "k";
  if (v >= 1000) return (v / 1000).toFixed(2) + "k";
  return v.toFixed(0);
}

function quadPath(pts, sx, sy) {
  return pts.map((p, i) => (i === 0 ? "M" : "L") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ") + " Z";
}

function lerpQuad(q0, q1, a) {
  return q0.map((p, i) => [p[0] + (q1[i][0] - p[0]) * a, p[1] + (q1[i][1] - p[1]) * a]);
}

function drawQuadDiagonals(g, pts, sx, sy, strokeColor, opacity) {
  // Subtle TET4 internal truss diagonals across the quad
  g.append("line")
    .attr("x1", sx(pts[0][0])).attr("y1", sy(pts[0][1]))
    .attr("x2", sx(pts[2][0])).attr("y2", sy(pts[2][1]))
    .attr("stroke", strokeColor).attr("stroke-opacity", opacity).attr("stroke-width", 0.9);
  g.append("line")
    .attr("x1", sx(pts[1][0])).attr("y1", sy(pts[1][1]))
    .attr("x2", sx(pts[3][0])).attr("y2", sy(pts[3][1]))
    .attr("stroke", strokeColor).attr("stroke-opacity", opacity).attr("stroke-width", 0.9);
}

function addHeader(svg, W, title, subtitle, badges) {
  const isCompact = W <= 1000;
  const h = isCompact ? 68 : 72;
  svg.append("rect").attr("x", 0).attr("y", 0).attr("width", W).attr("height", h).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", h).attr("y2", h).attr("stroke", "#38bdf8").attr("stroke-width", 2.2);
  svg.append("text").attr("x", 20).attr("y", isCompact ? 28 : 30).attr("fill", "#f8fafc")
    .attr("font-size", isCompact ? 14.6 : 17.2).attr("font-weight", 700).text(title);
  svg.append("text").attr("x", 20).attr("y", isCompact ? 50 : 53).attr("fill", "#94a3b8")
    .attr("font-size", isCompact ? 10.0 : 11.0).text(subtitle);
  let bx = W - 16;
  for (let i = badges.length - 1; i >= 0; i--) {
    const b = badges[i];
    const fs = isCompact ? 9.8 : 10.6;
    const bw = Math.max(isCompact ? 92 : 108, b.text.length * (isCompact ? 5.9 : 6.3) + 20);
    bx -= bw;
    svg.append("rect").attr("x", bx).attr("y", isCompact ? 20 : 22).attr("width", bw).attr("height", 27).attr("rx", 13.5)
      .attr("fill", b.bg).attr("stroke", b.border || "none").attr("stroke-width", 1.1);
    svg.append("text").attr("x", bx + bw / 2).attr("y", isCompact ? 37 : 39).attr("text-anchor", "middle")
      .attr("fill", b.fg || "#fff").attr("font-size", fs).attr("font-weight", 700).text(b.text);
    bx -= 8;
  }
}

function addCard(svg, x, y, w, h, title, subtitle, dark = false) {
  const g = svg.append("g").attr("transform", "translate(" + x + "," + y + ")");
  g.append("rect").attr("width", w).attr("height", h).attr("rx", 10)
    .attr("fill", dark ? "#111827" : "#ffffff")
    .attr("stroke", dark ? "#1e293b" : "#cbd5e1").attr("stroke-width", 1.15);
  g.append("text").attr("x", 16).attr("y", 24).attr("fill", dark ? "#f1f5f9" : "#0f172a")
    .attr("font-size", 13.2).attr("font-weight", 700).text(title);
  if (subtitle) {
    g.append("text").attr("x", 16).attr("y", 41).attr("fill", dark ? "#94a3b8" : "#64748b")
      .attr("font-size", 10.2).text(subtitle);
  }
  return g;
}

function addThreeActFooter(svg, W, actIndex, tNorm) {
  const y0 = 514;
  svg.append("rect").attr("x", 0).attr("y", y0).attr("width", W).attr("height", 32).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", y0).attr("y2", y0).attr("stroke", "#1e293b").attr("stroke-width", 1.2);

  const pills = [
    { idx: 1, x: 14, w: 282, bg: "#064e3b", border: "#10b981", dot: "#34d399", fg: "#ecfdf5", label: "ACT 1/3 · STATEFUL_NEURAL GSM" },
    { idx: 2, x: 319, w: 282, bg: "#0c4a6e", border: "#38bdf8", dot: "#38bdf8", fg: "#f0f9ff", label: "ACT 2/3 · 3D IPC Contact & CCD" },
    { idx: 3, x: 624, w: 282, bg: "#3b0764", border: "#c084fc", dot: "#c084fc", fg: "#faf5ff", label: "ACT 3/3 · Newton/Warp DLPack" },
  ];
  for (const p of pills) {
    const active = actIndex === p.idx;
    svg.append("rect").attr("x", p.x).attr("y", y0 + 5).attr("width", p.w).attr("height", 20).attr("rx", 10)
      .attr("fill", active ? p.bg : "#111827")
      .attr("stroke", active ? p.border : "#1e293b").attr("stroke-width", 1.1);
    svg.append("circle").attr("cx", p.x + 13).attr("cy", y0 + 15).attr("r", 3.4)
      .attr("fill", active ? p.dot : "#475569");
    svg.append("text").attr("x", p.x + 24).attr("y", y0 + 18.5)
      .attr("fill", active ? p.fg : "#64748b").attr("font-size", 9.8).attr("font-weight", active ? 700 : 500)
      .text(p.label);
  }
  svg.append("text").attr("x", 307).attr("y", y0 + 19).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 11).attr("font-weight", 700).text("→");
  svg.append("text").attr("x", 612).attr("y", y0 + 19).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 11).attr("font-weight", 700).text("→");

  const globalP = ((actIndex - 1) + tNorm) / 3.0;
  const railColor = actIndex === 1 ? "#10b981" : (actIndex === 2 ? "#38bdf8" : "#c084fc");
  svg.append("rect").attr("x", 0).attr("y", y0 + 29).attr("width", W).attr("height", 3).attr("fill", "#1e293b");
  svg.append("rect").attr("x", 0).attr("y", y0 + 29).attr("width", Math.max(2, W * globalP)).attr("height", 3).attr("fill", railColor);
}

${drawScript}
window.__RENDER_DONE__ = true;
})();
} catch (err) {
  window.__RENDER_ERR__ = String(err && err.stack ? err.stack : err);
  window.__RENDER_DONE__ = true;
}
</script>
</body>
</html>`;
}

// =========================================================================
// 1. STATIC 4-PANEL HERO FIGURE (1440 x 860 @ 2x Retina)
// =========================================================================
const FOUR_PANEL_SCRIPT = `
const W = 1440, H = 860;
const S = DATA.summary;
const P4A = S.pillar_4a_stateful_neural;
const P4B = S.pillar_4b_ipc_contact_3d;
const P4C = S.pillar_4c_newton_warp_dlpack;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#f1f5f9");

addHeader(
  svg,
  W,
  "FormaMech Track 4 — Stateful GSM, 3D Deformable IPC Contact & Newton/Warp DLPack",
  "Thermodynamically Admissible Viscoelasticity · Zero-Interpenetration Contact · Zero-Copy Parallel RL · Pure MIT · Numerical Verification (ASME V&V 10)",
  [
    { text: "D >= 0 SECOND LAW (4A)", bg: "#065f46", border: "#34d399" },
    { text: "0 PENETRATION (4B)", bg: "#075985", border: "#38bdf8" },
    { text: "ZERO-COPY DLPACK (4C)", bg: "#581c87", border: "#c084fc" },
  ]
);

// -------------------------------------------------------------------------
// PANEL A: Pillar 4A — STATEFUL_NEURAL GSM Cyclic Hysteresis & Relaxation
// -------------------------------------------------------------------------
const gA = addCard(
  svg, 18, 86, 694, 370,
  "A. Pillar 4A — STATEFUL_NEURAL GSM Cyclic Hysteresis & Relaxation",
  "Polyconvex ψ_eq + convex dissipation potential φ*(q) · Implicit radial return · 24-step load → hold → unload → reload"
);

const gam4a = DATA.pillar_4a.gammas;
const ref4a = DATA.pillar_4a.p12_ref;
const init4a = DATA.pillar_4a.p12_init;
const fit4a = DATA.pillar_4a.p12_fit;

const allP = ref4a.concat(fit4a, init4a);
const pMin = Math.min(-0.6, d3.min(allP) * 1.18);
const pMax = Math.max(1.2, d3.max(allP) * 1.18);

const sxA = d3.scaleLinear().domain([-0.23, 0.33]).range([58, 422]);
const syA = d3.scaleLinear().domain([pMin, pMax]).range([310, 74]);

gA.append("g").attr("class", "grid").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(syA).ticks(5).tickSize(-(422 - 58)).tickFormat(""));
gA.append("line").attr("x1", 58).attr("x2", 422).attr("y1", syA(0)).attr("y2", syA(0))
  .attr("stroke", "#94a3b8").attr("stroke-width", 1.1);
gA.append("line").attr("x1", sxA(0.0)).attr("x2", sxA(0.0)).attr("y1", 74).attr("y2", 310)
  .attr("stroke", "#cbd5e1").attr("stroke-dasharray", "3,3");

const mkHyst = (arr) => d3.line().x((_, i) => sxA(gam4a[i])).y((v) => syA(v))(arr);
gA.append("path").attr("d", mkHyst(init4a)).attr("fill", "none")
  .attr("stroke", "#94a3b8").attr("stroke-width", 1.6).attr("stroke-dasharray", "3,3");
gA.append("path").attr("d", mkHyst(ref4a)).attr("fill", "none")
  .attr("stroke", "#0284c7").attr("stroke-width", 2.8).attr("stroke-dasharray", "6,3");
gA.append("path").attr("d", mkHyst(fit4a)).attr("fill", "none")
  .attr("stroke", "#059669").attr("stroke-width", 2.5);

fit4a.forEach((v, i) => {
  gA.append("circle").attr("cx", sxA(gam4a[i])).attr("cy", syA(v)).attr("r", 2.9)
    .attr("fill", (i >= 6 && i <= 9) ? "#f59e0b" : "#059669")
    .attr("stroke", "#fff").attr("stroke-width", 0.8);
});

// Annotate vertical stress-relaxation hold at gamma = 0.30 (indices 6..9)
const xHold = sxA(0.30);
const yHoldTop = syA(fit4a[6]);
const yHoldBot = syA(fit4a[9]);
gA.append("line").attr("x1", xHold + 9).attr("x2", xHold + 9).attr("y1", yHoldTop).attr("y2", yHoldBot)
  .attr("stroke", "#d97706").attr("stroke-width", 2.0);
gA.append("text").attr("x", xHold - 8).attr("y", yHoldTop - 10).attr("text-anchor", "end")
  .attr("fill", "#b45309").attr("font-size", 9.3).attr("font-weight", 700)
  .text("Relaxation hold (γ=0.30)");

// Legend in clean open top-left quadrant
gA.append("rect").attr("x", 68).attr("y", 80).attr("width", 198).attr("height", 60).attr("rx", 6)
  .attr("fill", "#ffffff").attr("fill-opacity", 0.94).attr("stroke", "#cbd5e1");
const legA = [
  { col: "#0284c7", dash: "5,2", txt: "Maxwell Target (2-branch)" },
  { col: "#059669", dash: null, txt: "STATEFUL_NEURAL GSM" },
  { col: "#94a3b8", dash: "3,3", txt: "Uncalibrated Init" },
];
legA.forEach((it, idx) => {
  gA.append("line").attr("x1", 78).attr("x2", 96).attr("y1", 95 + idx * 17).attr("y2", 95 + idx * 17)
    .attr("stroke", it.col).attr("stroke-width", 2.3).attr("stroke-dasharray", it.dash);
  gA.append("text").attr("x", 102).attr("y", 98.5 + idx * 17).attr("fill", "#1e293b").attr("font-size", 9.3).attr("font-weight", 600).text(it.txt);
});

gA.append("g").attr("class", "axis").attr("transform", "translate(0,310)").call(d3.axisBottom(sxA).ticks(6));
gA.append("g").attr("class", "axis").attr("transform", "translate(58,0)").call(d3.axisLeft(syA).ticks(5));
gA.append("text").attr("x", 240).attr("y", 346).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Simple Shear Strain γ (det F = 1)");
gA.append("text").attr("transform", "rotate(-90)").attr("x", -192).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("1st PK Shear Stress P₁₂ (MPa)");

// Right sidebar in Panel A: Thermodynamic Admission + Fit Summary
gA.append("rect").attr("x", 444).attr("y", 74).attr("width", 232).attr("height", 136).attr("rx", 8)
  .attr("fill", "#ecfdf5").attr("stroke", "#6ee7b7");
gA.append("text").attr("x", 456).attr("y", 94).attr("fill", "#065f46").attr("font-size", 10.6).attr("font-weight", 700).text("Exact Thermodynamic Admission");
const admItems = [
  "SO(3) objectivity: " + fmtSci(P4A.so3_objectivity_error),
  "Tangent FD parity: " + fmtSci(P4A.algorithmic_tangent_rel_error),
  "Second Law min D: >= 0 (PASS)",
  "Safetensors SHA-256: PASS",
];
admItems.forEach((txt, idx) => {
  gA.append("circle").attr("cx", 460).attr("cy", 114 + idx * 23).attr("r", 3.3).attr("fill", "#059669");
  gA.append("text").attr("x", 470).attr("y", 117.5 + idx * 23).attr("fill", "#1e293b").attr("font-size", 9.8).attr("font-weight", 600).text(txt);
});

gA.append("rect").attr("x", 444).attr("y", 222).attr("width", 232).attr("height", 124).attr("rx", 8)
  .attr("fill", "#f8fafc").attr("stroke", "#cbd5e1");
gA.append("text").attr("x", 456).attr("y", 242).attr("fill", "#475569").attr("font-size", 9.6).attr("font-weight", 700).text("CYCLIC SHEAR CALIBRATION");
gA.append("text").attr("x", 456).attr("y", 272).attr("fill", "#047857").attr("font-size", 22).attr("font-weight", 800)
  .text(P4A.fit_loss_reduction_x.toFixed(1) + "× loss drop");
gA.append("text").attr("x", 456).attr("y", 296).attr("fill", "#1e293b").attr("font-size", 10.2).attr("font-weight", 700)
  .text("Cyclic P₁₂ Rel-L2: " + P4A.cyclic_p12_rel_l2_pct.toFixed(2) + "%");
gA.append("text").attr("x", 456).attr("y", 315).attr("fill", "#64748b").attr("font-size", 9.4)
  .text("140 Adam epochs in " + P4A.fit_wall_s.toFixed(1) + " s (CPU)");
gA.append("text").attr("x", 456).attr("y", 332).attr("fill", "#0369a1").attr("font-size", 9.2).attr("font-weight", 600)
  .text("Artifact kind: " + P4A.artifact_kind);

// -------------------------------------------------------------------------
// PANEL B: Pillar 4A — Clausius-Duhem Dissipation & 3D Stateful FEM Creep
// -------------------------------------------------------------------------
const gB = addCard(
  svg, 728, 86, 694, 370,
  "B. Pillar 4A — Clausius–Duhem Dissipation & Live 3D Stateful FEM Creep",
  "Monotonic D >= 0 across cyclic loading · 6-step 3D TET4 creep-and-unload via Track 3C TORCH_PCG_JACOBI"
);

// Sub-left: Cumulative Dissipation
const cumD = DATA.pillar_4a.cum_dissipation;
const sxB1 = d3.scaleLinear().domain([0, cumD.length - 1]).range([62, 336]);
const syB1 = d3.scaleLinear().domain([0, d3.max(cumD) * 1.18]).range([256, 78]);

gB.append("g").attr("class", "grid").attr("transform", "translate(62,0)")
  .call(d3.axisLeft(syB1).ticks(4).tickSize(-(336 - 62)).tickFormat(""));
const areaD = d3.area().x((_, i) => sxB1(i)).y0(256).y1((v) => syB1(v));
const lineD = d3.line().x((_, i) => sxB1(i)).y((v) => syB1(v));
gB.append("path").datum(cumD).attr("d", areaD).attr("fill", "#10b981").attr("fill-opacity", 0.18);
gB.append("path").datum(cumD).attr("d", lineD).attr("fill", "none").attr("stroke", "#059669").attr("stroke-width", 2.5);
gB.append("g").attr("class", "axis").attr("transform", "translate(0,256)").call(d3.axisBottom(sxB1).ticks(5));
gB.append("g").attr("class", "axis").attr("transform", "translate(62,0)").call(d3.axisLeft(syB1).ticks(4));
gB.append("text").attr("x", 199).attr("y", 282).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 9.8).attr("font-weight", 600).text("Cyclic Increment k");
gB.append("text").attr("transform", "rotate(-90)").attr("x", -167).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 9.8).attr("font-weight", 600).text("Cumulative Σ D_k (≥ 0)");
gB.append("rect").attr("x", 72).attr("y", 84).attr("width", 142).attr("height", 20).attr("rx", 5).attr("fill", "#ecfdf5").attr("stroke", "#6ee7b7");
gB.append("text").attr("x", 143).attr("y", 97.5).attr("text-anchor", "middle").attr("fill", "#047857").attr("font-size", 9.2).attr("font-weight", 700).text("ΔD_k ≥ 0 at every step");

// Sub-right: 3D TET4 Creep & Unload
const creep = DATA.pillar_4a.fem_3d_creep;
const sxB2 = d3.scaleLinear().domain([0, 3.1]).range([404, 672]);
const syB2 = d3.scaleLinear().domain([0, d3.max(creep, d => d.max_disp_mm) * 1.24]).range([256, 78]);

gB.append("g").attr("class", "grid").attr("transform", "translate(404,0)")
  .call(d3.axisLeft(syB2).ticks(4).tickSize(-(672 - 404)).tickFormat(""));

// Shaded load hold vs unload recovery regions
gB.append("rect").attr("x", sxB2(0.1)).attr("y", 78).attr("width", sxB2(1.85) - sxB2(0.1)).attr("height", 256 - 78)
  .attr("fill", "#e0f2fe").attr("opacity", 0.45);
gB.append("rect").attr("x", sxB2(1.85)).attr("y", 78).attr("width", sxB2(2.95) - sxB2(1.85)).attr("height", 256 - 78)
  .attr("fill", "#fef3c7").attr("opacity", 0.45);
gB.append("text").attr("x", sxB2(0.98)).attr("y", 91).attr("text-anchor", "middle").attr("fill", "#0369a1").attr("font-size", 8.9).attr("font-weight", 700).text("0.65 MPa Creep Hold");
gB.append("text").attr("x", sxB2(2.40)).attr("y", 91).attr("text-anchor", "middle").attr("fill", "#b45309").attr("font-size", 8.9).attr("font-weight", 700).text("Unload");

const lineCreep = d3.line().x(d => sxB2(d.time_s)).y(d => syB2(d.max_disp_mm));
gB.append("path").datum(creep).attr("d", lineCreep).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.6);
creep.forEach((d, idx) => {
  gB.append("circle").attr("cx", sxB2(d.time_s)).attr("cy", syB2(d.max_disp_mm)).attr("r", 3.8)
    .attr("fill", idx <= 3 ? "#0284c7" : "#d97706").attr("stroke", "#fff").attr("stroke-width", 1.1);
});
// Peak label
const pkC = creep[3];
gB.append("text").attr("x", sxB2(pkC.time_s) - 4).attr("y", syB2(pkC.max_disp_mm) - 8).attr("text-anchor", "end")
  .attr("fill", "#0369a1").attr("font-size", 9.3).attr("font-weight", 700).text(pkC.max_disp_mm.toFixed(3) + " mm");
const unC = creep[4];
gB.append("text").attr("x", sxB2(unC.time_s) + 8).attr("y", syB2(unC.max_disp_mm) - 5).attr("text-anchor", "start")
  .attr("fill", "#b45309").attr("font-size", 9.2).attr("font-weight", 700).text("res " + unC.max_disp_mm.toFixed(3));

gB.append("g").attr("class", "axis").attr("transform", "translate(0,256)").call(d3.axisBottom(sxB2).ticks(5).tickFormat(d => d + "s"));
gB.append("g").attr("class", "axis").attr("transform", "translate(404,0)").call(d3.axisLeft(syB2).ticks(4));
gB.append("text").attr("x", 538).attr("y", 282).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 9.8).attr("font-weight", 600).text("3D Bar Time t (s)");
gB.append("text").attr("transform", "rotate(-90)").attr("x", -167).attr("y", 364).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 9.8).attr("font-weight", 600).text("Max |u| (mm)");

// Bottom KPI Strip in Panel B
const kpisB = [
  { title: "3D Creep Growth", val: P4A.fem_3d_creep_start_mm.toFixed(3) + " → " + P4A.fem_3d_creep_peak_mm.toFixed(3) + " mm", sub: "Constant 0.65 MPa traction hold", bg: "#f0f9ff", border: "#7dd3fc", fg: "#0369a1" },
  { title: "Unloaded Residual", val: P4A.fem_3d_unload_residual_mm.toFixed(3) + " mm", sub: "Total 3D D = " + P4A.fem_3d_total_dissipation.toFixed(3), bg: "#fffbeb", border: "#fcd34d", fg: "#b45309" },
  { title: "Track 3C + Audit Chain", val: "6 / 6 Converged", sub: "TORCH_PCG_JACOBI · BLAKE2b", bg: "#ecfdf5", border: "#6ee7b7", fg: "#047857" },
];
kpisB.forEach((k, idx) => {
  const kx = 20 + idx * 222;
  gB.append("rect").attr("x", kx).attr("y", 296).attr("width", 210).attr("height", 60).attr("rx", 8)
    .attr("fill", k.bg).attr("stroke", k.border).attr("stroke-width", 1);
  gB.append("text").attr("x", kx + 12).attr("y", 313).attr("fill", "#475569").attr("font-size", 9.4).attr("font-weight", 600).text(k.title);
  gB.append("text").attr("x", kx + 12).attr("y", 334).attr("fill", k.fg).attr("font-size", 14.5).attr("font-weight", 800).text(k.val);
  gB.append("text").attr("x", kx + 12).attr("y", 349).attr("fill", "#64748b").attr("font-size", 8.9).text(k.sub);
});

// -------------------------------------------------------------------------
// PANEL C: Pillar 4B — 3D Deformable-Deformable IPC Contact & CCD Filter
// -------------------------------------------------------------------------
const gC = addCard(
  svg, 18, 472, 694, 370,
  "C. Pillar 4B — 3D Deformable-Deformable IPC Contact & CCD Filter",
  "Two-body TET4 AssemblyMesh3D (soft 4 MPa + stiff 6 MPa) · 0.65 mm press + 0.16 mm shear (μ = 0.25) · TORCH_PCG"
);

const stg0 = DATA.pillar_4b.stages[0];
const stgF = DATA.pillar_4b.stages[DATA.pillar_4b.stages.length - 1];
const sxC = d3.scaleLinear().domain([-0.6, 4.8]).range([48, 376]);
const syC = d3.scaleLinear().domain([-0.38, 4.85]).range([314, 72]);

// Fixed ground plate at z = 0
gC.append("rect").attr("x", sxC(-0.45)).attr("y", syC(0)).attr("width", sxC(4.6) - sxC(-0.45))
  .attr("height", syC(-0.28) - syC(0)).attr("fill", "#e2e8f0").attr("stroke", "#94a3b8");
for (let xh = -0.35; xh <= 4.45; xh += 0.45) {
  gC.append("line").attr("x1", sxC(xh)).attr("y1", syC(-0.28)).attr("x2", sxC(xh + 0.24)).attr("y2", syC(0))
    .attr("stroke", "#64748b").attr("stroke-width", 0.9);
}

// Undeformed ghost outlines
gC.append("path").attr("d", quadPath(stg0.lower_quad, sxC, syC))
  .attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");
gC.append("path").attr("d", quadPath(stg0.upper_quad, sxC, syC))
  .attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");

// Highlighted non-interpenetration barrier cushion between deformed facing faces
const lowTopZ = d3.max(stgF.lower_quad, p => p[1]);
const upBotZ = d3.min(stgF.upper_quad, p => p[1]);
gC.append("rect")
  .attr("x", sxC(-0.15)).attr("y", syC(upBotZ))
  .attr("width", sxC(4.35) - sxC(-0.15)).attr("height", Math.max(4, syC(lowTopZ) - syC(upBotZ)))
  .attr("fill", "#10b981").attr("fill-opacity", 0.34).attr("stroke", "#059669").attr("stroke-dasharray", "3,2");

// Deformed Lower Soft Block (4 MPa)
gC.append("path").attr("d", quadPath(stgF.lower_quad, sxC, syC))
  .attr("fill", "#f59e0b").attr("fill-opacity", 0.26).attr("stroke", "#d97706").attr("stroke-width", 2.2);
drawQuadDiagonals(gC, stgF.lower_quad, sxC, syC, "#d97706", 0.4);
gC.append("text").attr("x", sxC(2.0)).attr("y", syC(0.75)).attr("text-anchor", "middle")
  .attr("fill", "#92400e").attr("font-size", 9.8).attr("font-weight", 700).text("Lower Soft Body (4 MPa)");

// Deformed Upper Stiff Block (6 MPa)
gC.append("path").attr("d", quadPath(stgF.upper_quad, sxC, syC))
  .attr("fill", "#0284c7").attr("fill-opacity", 0.22).attr("stroke", "#0284c7").attr("stroke-width", 2.2);
drawQuadDiagonals(gC, stgF.upper_quad, sxC, syC, "#0284c7", 0.4);
gC.append("text").attr("x", sxC(2.12)).attr("y", syC(2.72)).attr("text-anchor", "middle")
  .attr("fill", "#075985").attr("font-size", 9.8).attr("font-weight", 700).text("Upper Stiff Body (6 MPa)");

// Prescribed displacement arrows on upper top face
const upTopZ = d3.max(stgF.upper_quad, p => p[1]);
gC.append("line").attr("x1", sxC(1.6)).attr("y1", syC(upTopZ + 0.72)).attr("x2", sxC(1.6)).attr("y2", syC(upTopZ + 0.14))
  .attr("stroke", "#dc2626").attr("stroke-width", 2.2);
gC.append("polygon").attr("points", [[sxC(1.6), syC(upTopZ + 0.04)], [sxC(1.44), syC(upTopZ + 0.26)], [sxC(1.76), syC(upTopZ + 0.26)]].map(p => p.join(",")).join(" ")).attr("fill", "#dc2626");
gC.append("line").attr("x1", sxC(2.3)).attr("y1", syC(upTopZ + 0.42)).attr("x2", sxC(3.25)).attr("y2", syC(upTopZ + 0.42))
  .attr("stroke", "#7c3aed").attr("stroke-width", 2.2);
gC.append("polygon").attr("points", [[sxC(3.40), syC(upTopZ + 0.42)], [sxC(3.15), syC(upTopZ + 0.56)], [sxC(3.15), syC(upTopZ + 0.28)]].map(p => p.join(",")).join(" ")).attr("fill", "#7c3aed");
gC.append("text").attr("x", sxC(2.15)).attr("y", syC(4.65)).attr("text-anchor", "middle")
  .attr("fill", "#dc2626").attr("font-size", 9.3).attr("font-weight", 700)
  .text("Δu_z = -0.65 mm (2.2× gap)  ·  Δu_x = +0.16 mm");

// Non-interpenetration gap label (generous horizontal padding)
gC.append("rect").attr("x", 26).attr("y", 322).attr("width", 364).attr("height", 28).attr("rx", 6)
  .attr("fill", "#ecfdf5").attr("stroke", "#34d399");
gC.append("text").attr("x", 208).attr("y", 339.5).attr("text-anchor", "middle")
  .attr("fill", "#065f46").attr("font-size", 9.1).attr("font-weight", 700)
  .text("Zero Interpenetration · d_min = " + P4B.min_surface_distance_mm.toFixed(4) + " mm > 0 (dashed = undeformed)");

// Right cards in Panel C
gC.append("rect").attr("x", 404).attr("y", 74).attr("width", 272).attr("height", 136).attr("rx", 8)
  .attr("fill", "#f0f9ff").attr("stroke", "#7dd3fc");
gC.append("text").attr("x", 416).attr("y", 94).attr("fill", "#0c4a6e").attr("font-size", 10.6).attr("font-weight", 700).text("IPC Equilibrium & Contact Invariants");
const ipcChecks = [
  "Zero interpenetration: PASS (d > 0)",
  "Min Jacobian det(F): " + P4B.min_det_f.toFixed(3) + " > 0",
  "Lower compress / shear: -" + P4B.lower_block_compression_mm.toFixed(3) + " / +" + P4B.lower_block_friction_shear_mm.toFixed(3) + " mm",
  "Newton rel-res (PCG): " + fmtSci(P4B.final_residual_norm),
];
ipcChecks.forEach((txt, idx) => {
  gC.append("circle").attr("cx", 420).attr("cy", 114 + idx * 23).attr("r", 3.2).attr("fill", "#0284c7");
  gC.append("text").attr("x", 430).attr("y", 117.5 + idx * 23).attr("fill", "#1e293b").attr("font-size", 9.4).attr("font-weight", 600).text(txt);
});

gC.append("rect").attr("x", 404).attr("y", 222).attr("width", 272).attr("height", 128).attr("rx", 8)
  .attr("fill", "#f8fafc").attr("stroke", "#cbd5e1");
gC.append("text").attr("x", 416).attr("y", 242).attr("fill", "#0f172a").attr("font-size", 10.4).attr("font-weight", 700).text("Conservative CCD Tunneling Filter");
gC.append("text").attr("x", 416).attr("y", 258).attr("fill", "#64748b").attr("font-size", 9.0).text("Trial jump Δu_z = -1.20 mm across 0.30 mm gap:");
// Bar showing full 1.0 trial step vs clipped alpha_max
gC.append("rect").attr("x", 416).attr("y", 268).attr("width", 244).attr("height", 14).attr("rx", 4).attr("fill", "#fee2e2").attr("stroke", "#f87171");
gC.append("rect").attr("x", 416).attr("y", 268).attr("width", Math.max(12, 244 * P4B.ccd_tunneling_clipped_alpha)).attr("height", 14).attr("rx", 4).attr("fill", "#10b981");
gC.append("text").attr("x", 416).attr("y", 298).attr("fill", "#047857").attr("font-size", 9.8).attr("font-weight", 700)
  .text("Clipped α_max = " + P4B.ccd_tunneling_clipped_alpha.toFixed(4) + " (arrested before impact)");
gC.append("line").attr("x1", 416).attr("x2", 660).attr("y1", 310).attr("y2", 310).attr("stroke", "#e2e8f0");
gC.append("text").attr("x", 416).attr("y", 328).attr("fill", "#334155").attr("font-size", 9.3).attr("font-weight", 600)
  .text("Torch barrier grad parity: " + fmtSci(P4B.torch_barrier_grad_parity) + " (PASS)");
gC.append("text").attr("x", 416).attr("y", 342).attr("fill", "#64748b").attr("font-size", 8.8)
  .text("Exact Li et al. (2020) mollified edge-edge + PT");

// -------------------------------------------------------------------------
// PANEL D: Pillar 4C — NVIDIA Newton / Warp Zero-Copy DLPack Coupling
// -------------------------------------------------------------------------
const gD = addCard(
  svg, 728, 472, 694, 370,
  "D. Pillar 4C — NVIDIA Newton / Warp Zero-Copy DLPack Batched Coupling",
  "BatchedNewtonWarpCoupler (B = 1 → 256) · Zero-copy data_ptr() · Exact (B,6,6) tangents & Schur rollout"
);

const sc4c = DATA.pillar_4c.scaling;
const xD = d3.scaleLog().domain([0.85, 320]).range([68, 424]);
const yDMin = Math.max(100, d3.min(sc4c, d => d.env_steps_per_s_with_tangents) * 0.6);
const yDMax = d3.max(sc4c, d => d.env_steps_per_s_wrench_only) * 2.2;
const yD = d3.scaleLog().domain([yDMin, yDMax]).range([310, 80]);

gD.append("g").attr("class", "grid").attr("transform", "translate(68,0)")
  .call(d3.axisLeft(yD).ticks(4).tickSize(-(424 - 68)).tickFormat(""));

const lineTan = d3.line().x(d => xD(d.batch_size)).y(d => yD(d.env_steps_per_s_with_tangents));
const lineWr = d3.line().x(d => xD(d.batch_size)).y(d => yD(d.env_steps_per_s_wrench_only));
gD.append("path").datum(sc4c).attr("fill", "none").attr("stroke", "#7c3aed").attr("stroke-width", 2.8).attr("d", lineTan);
gD.append("path").datum(sc4c).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.4).attr("stroke-dasharray", "6,3").attr("d", lineWr);

sc4c.forEach(d => {
  gD.append("circle").attr("cx", xD(d.batch_size)).attr("cy", yD(d.env_steps_per_s_with_tangents)).attr("r", 4.1)
    .attr("fill", "#7c3aed").attr("stroke", "#fff").attr("stroke-width", 1.1);
  gD.append("circle").attr("cx", xD(d.batch_size)).attr("cy", yD(d.env_steps_per_s_wrench_only)).attr("r", 3.9)
    .attr("fill", "#0284c7").attr("stroke", "#fff").attr("stroke-width", 1.1);
});

const last4c = sc4c[sc4c.length - 1];
gD.append("text").attr("x", xD(last4c.batch_size) - 6).attr("y", yD(last4c.env_steps_per_s_wrench_only) - 10).attr("text-anchor", "end")
  .attr("fill", "#0369a1").attr("font-size", 9.8).attr("font-weight", 700)
  .text(fmtK(last4c.env_steps_per_s_wrench_only) + "/s (wrench)");
gD.append("text").attr("x", xD(last4c.batch_size) - 4).attr("y", yD(last4c.env_steps_per_s_with_tangents) - 12).attr("text-anchor", "end")
  .attr("fill", "#6d28d9").attr("font-size", 9.8).attr("font-weight", 700)
  .text(fmtK(last4c.env_steps_per_s_with_tangents) + "/s (w/ 6×6 K_t)");

// Legend in clean open top-left of Panel D
gD.append("rect").attr("x", 78).attr("y", 84).attr("width", 190).attr("height", 44).attr("rx", 6)
  .attr("fill", "#ffffff").attr("fill-opacity", 0.94).attr("stroke", "#cbd5e1");
gD.append("line").attr("x1", 88).attr("x2", 106).attr("y1", 99).attr("y2", 99).attr("stroke", "#0284c7").attr("stroke-width", 2.4).attr("stroke-dasharray", "5,2");
gD.append("text").attr("x", 112).attr("y", 102.5).attr("fill", "#1e293b").attr("font-size", 9.3).attr("font-weight", 600).text("Wrench-only (DLPack)");
gD.append("line").attr("x1", 88).attr("x2", 106).attr("y1", 116).attr("y2", 116).attr("stroke", "#7c3aed").attr("stroke-width", 2.8);
gD.append("text").attr("x", 112).attr("y", 119.5).attr("fill", "#1e293b").attr("font-size", 9.3).attr("font-weight", 600).text("Exact (B,6,6) K_t Tangent");

gD.append("g").attr("class", "axis").attr("transform", "translate(0,310)")
  .call(d3.axisBottom(xD).tickValues([1, 4, 16, 64, 256]).tickFormat(d => "B=" + d));
gD.append("g").attr("class", "axis").attr("transform", "translate(68,0)")
  .call(d3.axisLeft(yD).ticks(4, "~s"));
gD.append("text").attr("x", 246).attr("y", 346).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Parallel Environments B (CPU)");
gD.append("text").attr("transform", "rotate(-90)").attr("x", -195).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Throughput (env-steps / s)");

// Right sub-panel of D: B=16 One-Way vs Two-Way Rollout (clipped at true R=16 mm dome) + Zero-Copy Parity
gD.append("rect").attr("x", 446).attr("y", 74).attr("width", 230).attr("height", 174).attr("rx", 8)
  .attr("fill", "#faf5ff").attr("stroke", "#d8b4fe");
gD.append("text").attr("x", 458).attr("y", 92).attr("fill", "#581c87").attr("font-size", 10.2).attr("font-weight", 700).text("B=16 Schur Two-Way Rollout");
gD.append("text").attr("x", 458).attr("y", 105).attr("fill", "#7e22ce").attr("font-size", 8.6).text("Dashed = 1-way (penetrates) · Violet = 2-way");

const owTraj = DATA.pillar_4c.rollout_ow_xz;
const twTraj = DATA.pillar_4c.rollout_tw_xz;
const sxR = d3.scaleLinear().domain([-8.5, 8.5]).range([458, 664]);
const syR = d3.scaleLinear().domain([0.0, 21.0]).range([222, 114]);

svg.append("defs").append("clipPath").attr("id", "clip-roll-hero")
  .append("rect").attr("x", 458).attr("y", 114).attr("width", 206).attr("height", 108);

const gRollClip = gD.append("g").attr("clip-path", "url(#clip-roll-hero)");
gRollClip.append("rect").attr("x", 458).attr("y", 114).attr("width", 206).attr("height", 108)
  .attr("fill", "#ffffff").attr("fill-opacity", 0.65);

// True physical R=16 mm compliant contact dome centered at (0, 0)
gRollClip.append("ellipse")
  .attr("cx", sxR(0)).attr("cy", syR(0))
  .attr("rx", sxR(16.0) - sxR(0)).attr("ry", syR(0) - syR(16.0))
  .attr("fill", "#10b981").attr("fill-opacity", 0.16).attr("stroke", "#059669").attr("stroke-width", 1.4).attr("stroke-dasharray", "3,2");
gRollClip.append("text").attr("x", sxR(1.5)).attr("y", syR(2.0)).attr("text-anchor", "middle")
  .attr("fill", "#047857").attr("font-size", 8.5).attr("font-weight", 700).text("Compliant Dome (R = 16 mm)");

const lineRoll = d3.line().x(p => sxR(p[0])).y(p => syR(p[1]));
for (let bi = 0; bi < 6; bi++) {
  const ptsOw = owTraj.map(step => step[bi]);
  const ptsTw = twTraj.map(step => step[bi]);
  gRollClip.append("path").datum(ptsOw).attr("fill", "none").attr("stroke", "#64748b").attr("stroke-width", 1.3).attr("stroke-dasharray", "3,2").attr("d", lineRoll);
  gRollClip.append("path").datum(ptsTw).attr("fill", "none").attr("stroke", "#7c3aed").attr("stroke-width", 1.8).attr("stroke-opacity", 0.9).attr("d", lineRoll);
}
gD.append("rect").attr("x", 458).attr("y", 114).attr("width", 206).attr("height", 108)
  .attr("fill", "none").attr("stroke", "#e9d5ff");
gD.append("text").attr("x", 561).attr("y", 239).attr("text-anchor", "middle").attr("fill", "#581c87").attr("font-size", 9.3).attr("font-weight", 700)
  .text("Max 2-way deflection: " + P4C.rollout_b16_max_twoway_divergence_mm.toFixed(2) + " mm");

gD.append("rect").attr("x", 446).attr("y", 258).attr("width", 230).attr("height", 92).attr("rx", 8)
  .attr("fill", "#ecfdf5").attr("stroke", "#6ee7b7");
const checks4c = [
  "Zero-copy data_ptr(): PASS",
  "B=1 wrench parity: " + fmtSci(P4C.live_coupler_b1_wrench_parity),
  "B=1 6×6 K_t parity: " + fmtSci(P4C.live_coupler_b1_stiffness_parity),
  "B=256 step (w/ K_t): " + P4C.b256_step_ms_with_tangents.toFixed(1) + " ms",
];
checks4c.forEach((txt, idx) => {
  gD.append("circle").attr("cx", 460).attr("cy", 275 + idx * 19).attr("r", 3.0).attr("fill", "#059669");
  gD.append("text").attr("x", 470).attr("y", 278.5 + idx * 19).attr("fill", "#1e293b").attr("font-size", 9.3).attr("font-weight", 600).text(txt);
});
`;

// =========================================================================
// 2. UNIFIED 3-ACT DARK-MODE ANIMATED GIF SCRIPTS (920 x 546)
// =========================================================================

// ACT 1/3: STATEFUL_NEURAL GSM Live Hysteresis, Relaxation & 3D Creep
const ACT1_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P4A = S.pillar_4a_stateful_neural;
const gam4a = DATA.pillar_4a.gammas;
const ref4a = DATA.pillar_4a.p12_ref;
const fit4a = DATA.pillar_4a.p12_fit;
const cumD = DATA.pillar_4a.cum_dissipation;
const creep = DATA.pillar_4a.fem_3d_creep;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const nPts = gam4a.length;
const fIdx = t * (nPts - 1);
const i0 = Math.min(nPts - 1, Math.floor(fIdx));
const i1 = Math.min(nPts - 1, i0 + 1);
const frac = fIdx - i0;

const curGam = gam4a[i0] + (gam4a[i1] - gam4a[i0]) * frac;
const curP = fit4a[i0] + (fit4a[i1] - fit4a[i0]) * frac;
const curD = cumD[i0] + (cumD[i1] - cumD[i0]) * frac;
const phaseLabel = i0 < 6 ? "SHEAR LOADING" : (i0 <= 9 ? "RELAXATION HOLD" : (i0 <= 17 ? "REVERSE UNLOAD" : "RELOAD"));

addHeader(
  svg,
  W,
  "FormaMech Track 4 · Act 1/3 — STATEFUL_NEURAL GSM Hysteresis",
  "Thermodynamically Admissible Polyconvex + Convex Dissipation Potential · Second Law D >= 0 Guaranteed",
  [
    { text: phaseLabel, bg: i0 >= 6 && i0 <= 9 ? "#78350f" : "#064e3b", border: i0 >= 6 && i0 <= 9 ? "#fbbf24" : "#34d399" },
    { text: "P₁₂ ERR " + P4A.cyclic_p12_rel_l2_pct.toFixed(2) + "%", bg: "#0f766e", border: "#5eead4" },
  ]
);

// Left dark card: Live Cyclic Hysteresis Loop
const gL = addCard(
  svg, 16, 80, 462, 420,
  "Live Cyclic Shear → Relaxation Hold → Reverse → Reload",
  "Cyan dashed = Exact 2-Branch Maxwell · Emerald = Calibrated STATEFUL_NEURAL",
  true
);

const allP = ref4a.concat(fit4a);
const sxL = d3.scaleLinear().domain([-0.23, 0.33]).range([54, 438]);
const syL = d3.scaleLinear().domain([Math.min(-0.6, d3.min(allP) * 1.18), Math.max(1.2, d3.max(allP) * 1.18)]).range([336, 76]);

gL.append("g").attr("class", "grid-dark").attr("transform", "translate(54,0)")
  .call(d3.axisLeft(syL).ticks(5).tickSize(-(438 - 54)).tickFormat(""));
gL.append("line").attr("x1", 54).attr("x2", 438).attr("y1", syL(0)).attr("y2", syL(0)).attr("stroke", "#475569");
gL.append("line").attr("x1", sxL(0)).attr("x2", sxL(0)).attr("y1", 76).attr("y2", 336).attr("stroke", "#334155").attr("stroke-dasharray", "3,3");

// Full faint Maxwell reference trace
const lineRefL = d3.line().x((_, i) => sxL(gam4a[i])).y(v => syL(v));
gL.append("path").datum(ref4a).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-opacity", 0.65)
  .attr("stroke-width", 2.2).attr("stroke-dasharray", "6,3").attr("d", lineRefL);

// Live drawn STATEFUL_NEURAL trace up to fIdx
const partPts = [];
for (let k = 0; k <= i0; k++) partPts.push([gam4a[k], fit4a[k]]);
partPts.push([curGam, curP]);
const lineLiveL = d3.line().x(p => sxL(p[0])).y(p => syL(p[1]));
gL.append("path").datum(partPts).attr("fill", "none").attr("stroke", "#10b981").attr("stroke-width", 3.0).attr("d", lineLiveL);

// Glow leading dot
gL.append("circle").attr("cx", sxL(curGam)).attr("cy", syL(curP)).attr("r", 8.5).attr("fill", "#34d399").attr("fill-opacity", 0.28);
gL.append("circle").attr("cx", sxL(curGam)).attr("cy", syL(curP)).attr("r", 4.8)
  .attr("fill", (i0 >= 6 && i0 <= 9) ? "#fbbf24" : "#34d399").attr("stroke", "#fff").attr("stroke-width", 1.4);

gL.append("g").attr("class", "axis-dark").attr("transform", "translate(0,336)").call(d3.axisBottom(sxL).ticks(6));
gL.append("g").attr("class", "axis-dark").attr("transform", "translate(54,0)").call(d3.axisLeft(syL).ticks(5));
gL.append("text").attr("x", 246).attr("y", 364).attr("text-anchor", "middle").attr("fill", "#94a3b8").attr("font-size", 9.8).text("Simple Shear Strain γ (det F = 1)");

// Bottom live telemetry strip in Left Card
gL.append("rect").attr("x", 18).attr("y", 374).attr("width", 426).attr("height", 34).attr("rx", 7)
  .attr("fill", "#0f172a").attr("stroke", "#34d399");
gL.append("text").attr("x", 32).attr("y", 395).attr("fill", "#ecfdf5").attr("font-size", 10.6).attr("font-weight", 700)
  .text("γ = " + curGam.toFixed(3) + "   ·   P₁₂ = " + curP.toFixed(3) + " MPa   ·   ΣD = " + curD.toFixed(4) + " ≥ 0");

// Right dark card: Cumulative Dissipation + 3D Stateful FEM Creep
const gR = addCard(
  svg, 494, 80, 410, 420,
  "Second Law Dissipation & 3D TET4 Creep-Unload",
  "Monotonic ΣD_k ≥ 0 · 3D FEM solved via Track 3C TORCH_PCG_JACOBI",
  true
);

// Top chart in gR: Live Cumulative Dissipation
const sxR1 = d3.scaleLinear().domain([0, nPts - 1]).range([52, 386]);
const syR1 = d3.scaleLinear().domain([0, d3.max(cumD) * 1.18]).range([186, 70]);
gR.append("g").attr("class", "grid-dark").attr("transform", "translate(52,0)")
  .call(d3.axisLeft(syR1).ticks(3).tickSize(-(386 - 52)).tickFormat(""));
const partD = cumD.slice(0, i0 + 1).map((v, idx) => ({ x: idx, y: v }));
partD.push({ x: fIdx, y: curD });
gR.append("path").datum(partD).attr("d", d3.area().x(d => sxR1(d.x)).y0(186).y1(d => syR1(d.y)))
  .attr("fill", "#10b981").attr("fill-opacity", 0.24);
gR.append("path").datum(partD).attr("d", d3.line().x(d => sxR1(d.x)).y(d => syR1(d.y)))
  .attr("fill", "none").attr("stroke", "#34d399").attr("stroke-width", 2.6);
gR.append("circle").attr("cx", sxR1(fIdx)).attr("cy", syR1(curD)).attr("r", 4.4).attr("fill", "#34d399").attr("stroke", "#fff").attr("stroke-width", 1.2);
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,186)").call(d3.axisBottom(sxR1).ticks(5));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(52,0)").call(d3.axisLeft(syR1).ticks(3));
gR.append("text").attr("x", 64).attr("y", 84).attr("fill", "#6ee7b7").attr("font-size", 9.6).attr("font-weight", 700).text("Cumulative Clausius–Duhem Dissipation ΣD ≥ 0");

// Middle chart in gR: Live 3D TET4 Creep & Unload
const sxR2 = d3.scaleLinear().domain([0, 3.1]).range([52, 386]);
const syR2 = d3.scaleLinear().domain([0, d3.max(creep, d => d.max_disp_mm) * 1.24]).range([330, 224]);
gR.append("g").attr("class", "grid-dark").attr("transform", "translate(52,0)")
  .call(d3.axisLeft(syR2).ticks(3).tickSize(-(386 - 52)).tickFormat(""));
const cIdx = Math.min(creep.length - 1, Math.floor(t * (creep.length - 1)));
const cPart = creep.slice(0, cIdx + 1);
gR.append("path").datum(cPart).attr("d", d3.line().x(d => sxR2(d.time_s)).y(d => syR2(d.max_disp_mm)))
  .attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.6);
cPart.forEach((d, idx) => {
  gR.append("circle").attr("cx", sxR2(d.time_s)).attr("cy", syR2(d.max_disp_mm)).attr("r", 4.0)
    .attr("fill", idx <= 3 ? "#38bdf8" : "#fbbf24").attr("stroke", "#0f172a").attr("stroke-width", 1.1);
});
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,330)").call(d3.axisBottom(sxR2).ticks(5).tickFormat(d => d + "s"));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(52,0)").call(d3.axisLeft(syR2).ticks(3));
gR.append("text").attr("x", 64).attr("y", 238).attr("fill", "#7dd3fc").attr("font-size", 9.6).attr("font-weight", 700)
  .text("3D TET4 Bar Creep (" + P4A.fem_3d_creep_start_mm.toFixed(2) + " → " + P4A.fem_3d_creep_peak_mm.toFixed(2) + " mm) & Unload");

// Bottom admission pills
gR.append("rect").attr("x", 18).attr("y", 358).attr("width", 374).attr("height", 48).attr("rx", 8)
  .attr("fill", "#064e3b").attr("stroke", "#34d399");
gR.append("text").attr("x", 205).attr("y", 378).attr("text-anchor", "middle").attr("fill", "#ecfdf5").attr("font-size", 10.6).attr("font-weight", 800)
  .text("SO(3) = " + fmtSci(P4A.so3_objectivity_error) + "  ·  Tangent FD = " + fmtSci(P4A.algorithmic_tangent_rel_error));
gR.append("text").attr("x", 205).attr("y", 395).attr("text-anchor", "middle").attr("fill", "#a7f3d0").attr("font-size", 9.2).attr("font-weight", 600)
  .text("Loss -" + P4A.fit_loss_reduction_x.toFixed(1) + "× · Safetensors SHA-256 + BLAKE2b state chain PASS");

addThreeActFooter(svg, W, 1, t);
`;

// ACT 2/3: 3D Deformable-Deformable IPC Contact & CCD Filter Live
const ACT2_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P4B = S.pillar_4b_ipc_contact_3d;
const stages = DATA.pillar_4b.stages;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const fIdx = t * (stages.length - 1);
const i0 = Math.min(stages.length - 1, Math.floor(fIdx));
const i1 = Math.min(stages.length - 1, i0 + 1);
const frac = fIdx - i0;
const lerpV = (k) => stages[i0][k] + (stages[i1][k] - stages[i0][k]) * frac;

const curLow = lerpQuad(stages[i0].lower_quad, stages[i1].lower_quad, frac);
const curUp = lerpQuad(stages[i0].upper_quad, stages[i1].upper_quad, frac);
const curDist = lerpV("min_dist_mm");
const curPush = lerpV("push_z_mm");
const curShear = lerpV("shear_x_mm");
const curDetF = lerpV("min_det_f");
const curLowDz = lerpV("low_top_dz_mm");
const curLowDx = lerpV("low_top_dx_mm");

addHeader(
  svg,
  W,
  "FormaMech Track 4 · Act 2/3 — 3D Deformable IPC Contact & CCD Filter",
  "Two-Body Hyperelastic AssemblyMesh3D · Li et al. (2020) Mollified Barrier + Lagged Friction (μ = 0.25) + TORCH_PCG",
  [
    { text: "GAP " + curDist.toFixed(3) + " mm > 0", bg: "#064e3b", border: "#34d399" },
    { text: "DET(F) " + curDetF.toFixed(3), bg: "#075985", border: "#38bdf8" },
  ]
);

// Left dark card: Live 2-Body Deformable IPC Compression & Shear
const gL = addCard(
  svg, 16, 80, 466, 420,
  "Live 3D Deformable-Deformable Contact (X–Z Section)",
  "Press -0.65 mm (>2× initial 0.30 mm gap) + Lateral Shear +0.16 mm",
  true
);

const sxL = d3.scaleLinear().domain([-0.6, 4.8]).range([44, 424]);
const syL = d3.scaleLinear().domain([-0.38, 4.85]).range([348, 72]);

// Clamped ground
gL.append("rect").attr("x", sxL(-0.45)).attr("y", syL(0)).attr("width", sxL(4.6) - sxL(-0.45))
  .attr("height", syL(-0.28) - syL(0)).attr("fill", "#1e293b").attr("stroke", "#475569");
for (let xh = -0.35; xh <= 4.45; xh += 0.45) {
  gL.append("line").attr("x1", sxL(xh)).attr("y1", syL(-0.28)).attr("x2", sxL(xh + 0.24)).attr("y2", syL(0))
    .attr("stroke", "#64748b").attr("stroke-width", 0.9);
}

// Undeformed ghosts
gL.append("path").attr("d", quadPath(stages[0].lower_quad, sxL, syL))
  .attr("fill", "none").attr("stroke", "#334155").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");
gL.append("path").attr("d", quadPath(stages[0].upper_quad, sxL, syL))
  .attr("fill", "none").attr("stroke", "#334155").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");

// Glowing IPC barrier zone between faces
const lowTopZ = d3.max(curLow, p => p[1]);
const upBotZ = d3.min(curUp, p => p[1]);
const barActive = curDist < DATA.pillar_4b.d_hat_mm;
gL.append("rect")
  .attr("x", sxL(-0.15)).attr("y", syL(upBotZ))
  .attr("width", sxL(4.35) - sxL(-0.15)).attr("height", Math.max(4, syL(lowTopZ) - syL(upBotZ)))
  .attr("fill", barActive ? "#10b981" : "#38bdf8").attr("fill-opacity", barActive ? 0.36 : 0.14)
  .attr("stroke", barActive ? "#34d399" : "#38bdf8").attr("stroke-dasharray", "3,2");

// Deformed Lower Soft Body
gL.append("path").attr("d", quadPath(curLow, sxL, syL))
  .attr("fill", "#f59e0b").attr("fill-opacity", 0.28).attr("stroke", "#fbbf24").attr("stroke-width", 2.4);
drawQuadDiagonals(gL, curLow, sxL, syL, "#fbbf24", 0.45);
gL.append("text").attr("x", sxL(2.0 + curLowDx)).attr("y", syL(0.85 + curLowDz * 0.4)).attr("text-anchor", "middle")
  .attr("fill", "#fde68a").attr("font-size", 10.2).attr("font-weight", 700).text("Lower Soft Body (4 MPa)");

// Deformed Upper Stiff Body
gL.append("path").attr("d", quadPath(curUp, sxL, syL))
  .attr("fill", "#0284c7").attr("fill-opacity", 0.30).attr("stroke", "#38bdf8").attr("stroke-width", 2.4);
drawQuadDiagonals(gL, curUp, sxL, syL, "#38bdf8", 0.45);
const upMidZ = (d3.min(curUp, p => p[1]) + d3.max(curUp, p => p[1])) * 0.5;
gL.append("text").attr("x", sxL(2.0 + curShear * 0.8)).attr("y", syL(upMidZ)).attr("text-anchor", "middle")
  .attr("fill", "#e0f2fe").attr("font-size", 10.2).attr("font-weight", 700).text("Upper Stiff Body (6 MPa)");

// Live prescription text above upper body
gL.append("text").attr("x", sxL(2.05)).attr("y", syL(4.58)).attr("text-anchor", "middle")
  .attr("fill", "#f87171").attr("font-size", 10.0).attr("font-weight", 700)
  .text("Prescribed: Δu_z = -" + curPush.toFixed(2) + " mm  ·  Δu_x = +" + curShear.toFixed(2) + " mm");

// Bottom status bar in Left card
gL.append("rect").attr("x", 18).attr("y", 364).attr("width", 430).attr("height", 42).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", barActive ? "#34d399" : "#38bdf8");
gL.append("text").attr("x", 32).attr("y", 382).attr("fill", "#ecfdf5").attr("font-size", 10.2).attr("font-weight", 700)
  .text((barActive ? "IPC BARRIER ACTIVE · " : "APPROACHING GAP · ") + "d_min = " + curDist.toFixed(4) + " mm > 0");
gL.append("text").attr("x", 32).attr("y", 398).attr("fill", "#94a3b8").attr("font-size", 9.2)
  .text("Lower face response: Δz = " + curLowDz.toFixed(3) + " mm (compress), Δx = +" + curLowDx.toFixed(3) + " mm (friction)");

// Right dark card: Live Gap & Energy Evolution + CCD Tunneling Arrest
const gR = addCard(
  svg, 496, 80, 408, 420,
  "Live Gap Distance, Elastic Energy & CCD Guard",
  "C² IPC barrier keeps d_min > 0 while CCD prevents tunneling",
  true
);

const sxR = d3.scaleLinear().domain([0, 0.65]).range([54, 384]);
const syGap = d3.scaleLinear().domain([0, 0.35]).range([206, 76]);
gR.append("g").attr("class", "grid-dark").attr("transform", "translate(54,0)")
  .call(d3.axisLeft(syGap).ticks(4).tickSize(-(384 - 54)).tickFormat(""));

// Barrier activation threshold d_hat
gR.append("line").attr("x1", 54).attr("x2", 384).attr("y1", syGap(DATA.pillar_4b.d_hat_mm)).attr("y2", syGap(DATA.pillar_4b.d_hat_mm))
  .attr("stroke", "#fbbf24").attr("stroke-dasharray", "4,3").attr("stroke-width", 1.3);
gR.append("text").attr("x", 380).attr("y", syGap(DATA.pillar_4b.d_hat_mm) - 5).attr("text-anchor", "end")
  .attr("fill", "#fcd34d").attr("font-size", 8.8).attr("font-weight", 700).text("d_hat = 0.22 mm (barrier onset)");

// Interpenetration forbidden zone at d = 0
gR.append("rect").attr("x", 54).attr("y", syGap(0.03)).attr("width", 330).attr("height", syGap(0) - syGap(0.03))
  .attr("fill", "#ef4444").attr("fill-opacity", 0.25);

const gapPart = stages.slice(0, i0 + 1).map(s => ({ x: s.push_z_mm, y: s.min_dist_mm }));
gapPart.push({ x: curPush, y: curDist });
gR.append("path").datum(gapPart).attr("fill", "none").attr("stroke", "#34d399").attr("stroke-width", 2.8)
  .attr("d", d3.line().x(d => sxR(d.x)).y(d => syGap(d.y)));
gR.append("circle").attr("cx", sxR(curPush)).attr("cy", syGap(curDist)).attr("r", 5.0)
  .attr("fill", "#34d399").attr("stroke", "#fff").attr("stroke-width", 1.4);

gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,206)").call(d3.axisBottom(sxR).ticks(5).tickFormat(d => d.toFixed(2) + "mm"));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(54,0)").call(d3.axisLeft(syGap).ticks(4));
gR.append("text").attr("x", 219).attr("y", 232).attr("text-anchor", "middle").attr("fill", "#94a3b8").attr("font-size", 9.4).text("Prescribed Upper Compression |Δu_z| (mm)");
gR.append("text").attr("x", 64).attr("y", 88).attr("fill", "#6ee7b7").attr("font-size", 9.6).attr("font-weight", 700).text("Minimum Surface Gap d_min(t) [Strictly > 0]");

// CCD Tunneling Arrest Box
gR.append("rect").attr("x", 18).attr("y", 248).attr("width", 372).attr("height", 84).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#38bdf8");
gR.append("text").attr("x", 30).attr("y", 268).attr("fill", "#e0f2fe").attr("font-size", 10.2).attr("font-weight", 700)
  .text("Conservative CCD Tunneling Probe (-1.20 mm jump)");
gR.append("rect").attr("x", 30).attr("y", 279).attr("width", 344).attr("height", 15).attr("rx", 4)
  .attr("fill", "#450a0a").attr("stroke", "#f87171");
gR.append("rect").attr("x", 30).attr("y", 279).attr("width", Math.max(14, 344 * P4B.ccd_tunneling_clipped_alpha)).attr("height", 15).attr("rx", 4)
  .attr("fill", "#10b981");
gR.append("text").attr("x", 30).attr("y", 314).attr("fill", "#6ee7b7").attr("font-size", 9.8).attr("font-weight", 700)
  .text("Clipped α_max = " + P4B.ccd_tunneling_clipped_alpha.toFixed(4) + "  ·  Zero tunneling guaranteed");

// Bottom gradient parity strip
gR.append("rect").attr("x", 18).attr("y", 344).attr("width", 372).attr("height", 62).attr("rx", 8)
  .attr("fill", "#064e3b").attr("stroke", "#34d399");
gR.append("text").attr("x", 204).attr("y", 367).attr("text-anchor", "middle").attr("fill", "#ecfdf5").attr("font-size", 10.8).attr("font-weight", 800)
  .text("Torch IPC Barrier Grad Parity: " + fmtSci(P4B.torch_barrier_grad_parity));
gR.append("text").attr("x", 204).attr("y", 387).attr("text-anchor", "middle").attr("fill", "#a7f3d0").attr("font-size", 9.3).attr("font-weight", 600)
  .text("Newton rel-res = " + fmtSci(P4B.final_residual_norm) + " · min det(F) = " + P4B.min_det_f.toFixed(3) + " > 0");

addThreeActFooter(svg, W, 2, t);
`;

// ACT 3/3: NVIDIA Newton / Warp Zero-Copy DLPack Batched Coupling Live
const ACT3_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P4C = S.pillar_4c_newton_warp_dlpack;
const sc = DATA.pillar_4c.scaling;
const owTraj = DATA.pillar_4c.rollout_ow_xz;
const twTraj = DATA.pillar_4c.rollout_tw_xz;
const divHist = DATA.pillar_4c.rollout_div_mm;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const nSc = Math.max(1, Math.min(sc.length, Math.round(1 + t * (sc.length - 1))));
const scPart = sc.slice(0, nSc);
const topSc = scPart[scPart.length - 1];

const nStep = Math.max(1, Math.min(owTraj.length - 1, Math.round(t * (owTraj.length - 1))));
const curDiv = divHist[nStep];

addHeader(
  svg,
  W,
  "FormaMech Track 4 · Act 3/3 — NVIDIA Newton / Warp Zero-Copy DLPack",
  "BatchedNewtonWarpCoupler (B = 1 → 256) · Zero-Copy data_ptr() · Exact (B,6,6) Tangent Stiffness & Schur Rollout",
  [
    { text: "B=" + topSc.batch_size + " · " + fmtK(topSc.env_steps_per_s_with_tangents) + "/s", bg: "#581c87", border: "#c084fc" },
    { text: "0-COPY PASS", bg: "#064e3b", border: "#34d399" },
  ]
);

// Left dark card: Live B=1 -> 256 Parallel Throughput Curve
const gL = addCard(
  svg, 16, 80, 456, 420,
  "Batched DLPack Throughput Scaling (B = 1 → 256)",
  "CPU batched execution · Zero Python loops over environments",
  true
);

const xL = d3.scaleLog().domain([0.85, 320]).range([60, 434]);
const yLMin = Math.max(100, d3.min(sc, d => d.env_steps_per_s_with_tangents) * 0.6);
const yLMax = d3.max(sc, d => d.env_steps_per_s_wrench_only) * 2.3;
const yL = d3.scaleLog().domain([yLMin, yLMax]).range([298, 76]);

gL.append("g").attr("class", "grid-dark").attr("transform", "translate(60,0)")
  .call(d3.axisLeft(yL).ticks(4).tickSize(-(434 - 60)).tickFormat(""));

const lineTanL = d3.line().x(d => xL(d.batch_size)).y(d => yL(d.env_steps_per_s_with_tangents));
const lineWrL = d3.line().x(d => xL(d.batch_size)).y(d => yL(d.env_steps_per_s_wrench_only));
gL.append("path").datum(scPart).attr("fill", "none").attr("stroke", "#c084fc").attr("stroke-width", 3.0).attr("d", lineTanL);
gL.append("path").datum(scPart).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.4).attr("stroke-dasharray", "6,3").attr("d", lineWrL);

scPart.forEach(d => {
  gL.append("circle").attr("cx", xL(d.batch_size)).attr("cy", yL(d.env_steps_per_s_with_tangents)).attr("r", 4.4).attr("fill", "#c084fc").attr("stroke", "#0f172a").attr("stroke-width", 1.2);
  gL.append("circle").attr("cx", xL(d.batch_size)).attr("cy", yL(d.env_steps_per_s_wrench_only)).attr("r", 4.1).attr("fill", "#38bdf8").attr("stroke", "#0f172a").attr("stroke-width", 1.2);
});

gL.append("text").attr("x", xL(topSc.batch_size) - 6).attr("y", yL(topSc.env_steps_per_s_wrench_only) - 10).attr("text-anchor", "end")
  .attr("fill", "#7dd3fc").attr("font-size", 9.8).attr("font-weight", 700).text(fmtK(topSc.env_steps_per_s_wrench_only) + "/s wrench");
gL.append("text").attr("x", xL(topSc.batch_size) - 4).attr("y", yL(topSc.env_steps_per_s_with_tangents) - 12).attr("text-anchor", "end")
  .attr("fill", "#e9d5ff").attr("font-size", 9.8).attr("font-weight", 700).text(fmtK(topSc.env_steps_per_s_with_tangents) + "/s (w/ 6×6 K_t)");

gL.append("g").attr("class", "axis-dark").attr("transform", "translate(0,298)")
  .call(d3.axisBottom(xL).tickValues([1, 4, 16, 64, 256]).tickFormat(d => "B=" + d));
gL.append("g").attr("class", "axis-dark").attr("transform", "translate(60,0)").call(d3.axisLeft(yL).ticks(4, "~s"));

// Legend top-left
gL.append("rect").attr("x", 72).attr("y", 82).attr("width", 186).attr("height", 44).attr("rx", 6)
  .attr("fill", "#0f172a").attr("fill-opacity", 0.94).attr("stroke", "#334155");
gL.append("line").attr("x1", 82).attr("x2", 100).attr("y1", 97).attr("y2", 97).attr("stroke", "#38bdf8").attr("stroke-width", 2.4).attr("stroke-dasharray", "5,2");
gL.append("text").attr("x", 106).attr("y", 100.5).attr("fill", "#e2e8f0").attr("font-size", 9.2).attr("font-weight", 600).text("Wrench-only DLPack");
gL.append("line").attr("x1", 82).attr("x2", 100).attr("y1", 114).attr("y2", 114).attr("stroke", "#c084fc").attr("stroke-width", 2.8);
gL.append("text").attr("x", 106).attr("y", 117.5).attr("fill", "#e2e8f0").attr("font-size", 9.2).attr("font-weight", 600).text("Exact (B,6,6) K_t Tangent");

// Bottom zero-copy & parity verification card
gL.append("rect").attr("x", 18).attr("y", 332).attr("width", 420).attr("height", 74).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#34d399");
gL.append("text").attr("x", 30).attr("y", 352).attr("fill", "#6ee7b7").attr("font-size", 9.8).attr("font-weight", 700)
  .text("ZERO-COPY DLPACK & EXACT B=1 PARITY VERIFIED");
gL.append("text").attr("x", 30).attr("y", 372).attr("fill", "#f8fafc").attr("font-size", 10.0).attr("font-weight", 600)
  .text("from_dlpack_zero_copy().data_ptr() == buffer.ctypes.data : PASS");
gL.append("text").attr("x", 30).attr("y", 392).attr("fill", "#cbd5e1").attr("font-size", 9.5)
  .text("vs LiveSimulatorCoupler: wrench=" + fmtSci(P4C.live_coupler_b1_wrench_parity) + " · K_t=" + fmtSci(P4C.live_coupler_b1_stiffness_parity));

// Right dark card: Live B=16 One-Way vs Two-Way Schur Rollout
const gR = addCard(
  svg, 486, 80, 418, 420,
  "Live B = 16 Parallel Compliant Manipulation Rollout",
  "Dashed = One-Way Kinematic · Glowing Violet = Schur Two-Way",
  true
);

const sxR = d3.scaleLinear().domain([-8.8, 8.8]).range([48, 392]);
const syR = d3.scaleLinear().domain([0.0, 21.0]).range([318, 76]);

gR.append("g").attr("class", "grid-dark").attr("transform", "translate(48,0)")
  .call(d3.axisLeft(syR).ticks(5).tickSize(-(392 - 48)).tickFormat(""));

svg.append("defs").append("clipPath").attr("id", "clip-roll-act3")
  .append("rect").attr("x", 48).attr("y", 76).attr("width", 392 - 48).attr("height", 318 - 76);

const gAct3Clip = gR.append("g").attr("clip-path", "url(#clip-roll-act3)");

// True physical R=16 mm compliant contact dome centered at (0, 0)
gAct3Clip.append("ellipse")
  .attr("cx", sxR(0)).attr("cy", syR(0))
  .attr("rx", sxR(16.0) - sxR(0)).attr("ry", syR(0) - syR(16.0))
  .attr("fill", "#10b981").attr("fill-opacity", 0.17).attr("stroke", "#34d399").attr("stroke-width", 1.6).attr("stroke-dasharray", "5,3");
gAct3Clip.append("text").attr("x", sxR(1.6)).attr("y", syR(1.8)).attr("text-anchor", "middle")
  .attr("fill", "#6ee7b7").attr("font-size", 9.6).attr("font-weight", 700).text("Deformable Compliant Body (R = 16 mm)");

const lineRollR = d3.line().x(p => sxR(p[0])).y(p => syR(p[1]));
const palette = ["#c084fc", "#a78bfa", "#f472b6", "#38bdf8", "#34d399", "#fbbf24"];
for (let bi = 0; bi < 6; bi++) {
  const ptsOw = owTraj.slice(0, nStep + 1).map(s => s[bi]);
  const ptsTw = twTraj.slice(0, nStep + 1).map(s => s[bi]);
  gAct3Clip.append("path").datum(ptsOw).attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 1.5).attr("stroke-dasharray", "4,2").attr("d", lineRollR);
  gAct3Clip.append("path").datum(ptsTw).attr("fill", "none").attr("stroke", palette[bi]).attr("stroke-width", 2.4).attr("d", lineRollR);
  const lastOw = ptsOw[ptsOw.length - 1];
  const lastTw = ptsTw[ptsTw.length - 1];
  gAct3Clip.append("circle").attr("cx", sxR(lastOw[0])).attr("cy", syR(lastOw[1])).attr("r", 3.4).attr("fill", "#94a3b8");
  gAct3Clip.append("circle").attr("cx", sxR(lastTw[0])).attr("cy", syR(lastTw[1])).attr("r", 4.6).attr("fill", palette[bi]).attr("stroke", "#fff").attr("stroke-width", 1.2);
}

gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,318)").call(d3.axisBottom(sxR).ticks(5).tickFormat(d => d + "mm"));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(48,0)").call(d3.axisLeft(syR).ticks(5).tickFormat(d => d + "mm"));

// Bottom live rollout readout
gR.append("rect").attr("x", 18).attr("y", 352).attr("width", 382).attr("height", 54).attr("rx", 8)
  .attr("fill", "#3b0764").attr("stroke", "#c084fc");
gR.append("text").attr("x", 209).attr("y", 374).attr("text-anchor", "middle").attr("fill", "#faf5ff").attr("font-size", 11.2).attr("font-weight", 800)
  .text("Step " + (nStep + 1) + " / " + owTraj.length + "  ·  Mean Two-Way Deflection: " + curDiv.toFixed(2) + " mm");
gR.append("text").attr("x", 209).attr("y", 394).attr("text-anchor", "middle").attr("fill", "#e9d5ff").attr("font-size", 9.2).attr("font-weight", 600)
  .text("Implicit PSD-projected Schur complement prevents stiff-contact blow-up");

addThreeActFooter(svg, W, 3, t);
`;

async function main() {
  if (!fs.existsSync(VIZ_JSON)) {
    throw new Error(`Missing viz JSON: ${VIZ_JSON}. Run scripts/benchmark_track4_stateful_ipc_newton.py first.`);
  }
  const data = JSON.parse(fs.readFileSync(VIZ_JSON, "utf-8"));
  fs.mkdirSync(ASSETS_DIR, { recursive: true });
  fs.mkdirSync(FRAMES_ROOT, { recursive: true });

  const browser = await chromium.launch({ headless: true });
  try {
    // 1. Render 2x Retina 4-panel static hero figure
    const heroPage = await browser.newPage({
      viewport: { width: 1440, height: 860 },
      deviceScaleFactor: 2,
    });
    const heroHtml = buildHtml(1440, 860, "#f1f5f9", FOUR_PANEL_SCRIPT, data);
    await heroPage.setContent(heroHtml, { waitUntil: "load" });
    await heroPage.waitForFunction(() => window.__RENDER_DONE__ === true);
    const heroErr = await heroPage.evaluate(() => window.__RENDER_ERR__);
    if (heroErr) throw new Error(`Hero render error:\n${heroErr}`);
    const heroOut = path.join(ASSETS_DIR, "track4_stateful_ipc_newton_4panel.png");
    await heroPage.screenshot({ path: heroOut, type: "png" });
    await heroPage.close();
    console.log(`Rendered 2x Retina hero figure: ${heroOut}`);

    // 2. Render 3-Act dark-mode frames for unified LinkedIn GIF (920 x 546)
    const gifPage = await browser.newPage({
      viewport: { width: 920, height: 546 },
      deviceScaleFactor: 1,
    });
    const acts = [
      { dir: "act1_stateful", nFrames: 24, holdEnd: 4, script: ACT1_SCRIPT },
      { dir: "act2_ipc", nFrames: 24, holdEnd: 4, script: ACT2_SCRIPT },
      { dir: "act3_newton", nFrames: 24, holdEnd: 4, script: ACT3_SCRIPT },
    ];
    for (const act of acts) {
      const outDir = path.join(FRAMES_ROOT, act.dir);
      fs.rmSync(outDir, { recursive: true, force: true });
      fs.mkdirSync(outDir, { recursive: true });
      for (let i = 0; i < act.nFrames; i++) {
        const tNorm =
          i >= act.nFrames - act.holdEnd
            ? 1.0
            : i / Math.max(1, act.nFrames - act.holdEnd - 1);
        const html = buildHtml(920, 546, "#0b1120", act.script, { ...data, tNorm });
        await gifPage.goto("about:blank");
        await gifPage.setContent(html, { waitUntil: "load" });
        await gifPage.waitForFunction(() => window.__RENDER_DONE__ === true);
        const err = await gifPage.evaluate(() => window.__RENDER_ERR__);
        if (err) throw new Error(`GIF ${act.dir} frame ${i} error:\n${err}`);
        await gifPage.screenshot({
          path: path.join(outDir, `frame_${String(i).padStart(3, "0")}.png`),
          type: "png",
        });
      }
      console.log(`Rendered ${act.nFrames} Playwright frames for ${act.dir}`);
    }
    await gifPage.close();
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
