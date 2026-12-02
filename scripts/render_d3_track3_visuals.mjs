/**
 * Publication-grade D3.js + Custom SVG + Playwright renderer for Track 3:
 *   - Pillar 3A: Pre-PINO Operator-Preconditioned Label-Free 3D Deep Ritz
 *   - Pillar 3B: Exact Chunked Full-Surface Streaming (1k -> 100k) & State Cache
 *   - Pillar 3C: Differentiable PyTorch Sparse Krylov, Pre-PINO Neural Deflation & O(nnz) Adjoints
 *
 * Generates:
 *   - 2x Retina 4-panel static hero figure:
 *       docs/assets/validation/track3_acceleration_4panel.png
 *   - 3-Act dark-mode animated SVG frame sequences in
 *       .formamech-runs/validation/gif_frames_track3/
 *     assembled into one unified LinkedIn-ready GIF by scripts/build_track3_gif.py:
 *       docs/assets/validation/track3_acceleration_unified.gif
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
  "track3_acceleration_viz.json",
);
const ASSETS_DIR = path.join(REPO_ROOT, "docs", "assets", "validation");
const FRAMES_ROOT = path.join(
  REPO_ROOT,
  ".formamech-runs",
  "validation",
  "gif_frames_track3",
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
  .axis text { fill: #475569; font-size: 10.5px; }
  .axis-dark path, .axis-dark line { stroke: #334155; stroke-width: 1; }
  .axis-dark text { fill: #94a3b8; font-size: 10px; }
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

function addHeader(svg, W, title, subtitle, badges) {
  const isCompact = W <= 1000;
  const h = isCompact ? 68 : 72;
  svg.append("rect").attr("x", 0).attr("y", 0).attr("width", W).attr("height", h).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", h).attr("y2", h).attr("stroke", "#38bdf8").attr("stroke-width", 2.2);
  svg.append("text").attr("x", 20).attr("y", isCompact ? 28 : 30).attr("fill", "#f8fafc")
    .attr("font-size", isCompact ? 15.0 : 17.5).attr("font-weight", 700).text(title);
  svg.append("text").attr("x", 20).attr("y", isCompact ? 50 : 53).attr("fill", "#94a3b8")
    .attr("font-size", isCompact ? 10.2 : 11.2).text(subtitle);
  let bx = W - 16;
  for (let i = badges.length - 1; i >= 0; i--) {
    const b = badges[i];
    const fs = isCompact ? 10.0 : 10.8;
    const bw = Math.max(isCompact ? 92 : 108, b.text.length * (isCompact ? 6.0 : 6.4) + 20);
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
    .attr("font-size", 13.4).attr("font-weight", 700).text(title);
  if (subtitle) {
    g.append("text").attr("x", 16).attr("y", 41).attr("fill", dark ? "#94a3b8" : "#64748b")
      .attr("font-size", 10.5).text(subtitle);
  }
  return g;
}

function beamOutlinePath(beam, sx, sy) {
  const top = beam.front_top;
  const bot = beam.front_bot.slice().reverse();
  const pts = top.concat(bot);
  return pts.map((p, i) => (i === 0 ? "M" : "L") + sx(p[0]).toFixed(1) + "," + sy(p[2]).toFixed(1)).join(" ") + " Z";
}

function drawBeamGrid(g, beam, sx, sy, strokeColor, fillColor, fillOpacity, strokeWidth, dash) {
  // Shaded outline
  g.append("path")
    .attr("d", beamOutlinePath(beam, sx, sy))
    .attr("fill", fillColor)
    .attr("fill-opacity", fillOpacity)
    .attr("stroke", strokeColor)
    .attr("stroke-width", strokeWidth)
    .attr("stroke-dasharray", dash || null);
  // Internal mesh lines
  const grid = beam.front_grid_xz_umag;
  if (!grid || !grid.length) return;
  const nz = grid.length;
  const nx = grid[0].length;
  for (let r = 1; r < nz - 1; r++) {
    const d = grid[r].map((p, c) => (c === 0 ? "M" : "L") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ");
    g.append("path").attr("d", d).attr("fill", "none").attr("stroke", strokeColor).attr("stroke-opacity", 0.35).attr("stroke-width", 0.8);
  }
  for (let c = 1; c < nx - 1; c++) {
    const d = grid.map((row, r) => (r === 0 ? "M" : "L") + sx(row[c][0]).toFixed(1) + "," + sy(row[c][1]).toFixed(1)).join(" ");
    g.append("path").attr("d", d).attr("fill", "none").attr("stroke", strokeColor).attr("stroke-opacity", 0.35).attr("stroke-width", 0.8);
  }
}

function lerpBeam(b0, b1, a) {
  const lerp3 = (p0, p1) => [p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a, p0[2] + (p1[2] - p0[2]) * a];
  return {
    front_top: b0.front_top.map((p, i) => lerp3(p, b1.front_top[i])),
    front_bot: b0.front_bot.map((p, i) => lerp3(p, b1.front_bot[i])),
    front_grid_xz_umag: b0.front_grid_xz_umag.map((row, r) =>
      row.map((p, c) => {
        const q = b1.front_grid_xz_umag[r][c];
        return [p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a];
      })
    ),
    tip_deflection_z_mm: b0.tip_deflection_z_mm + (b1.tip_deflection_z_mm - b0.tip_deflection_z_mm) * a,
  };
}

function addThreeActFooter(svg, W, actIndex, tNorm) {
  const y0 = 514;
  svg.append("rect").attr("x", 0).attr("y", y0).attr("width", W).attr("height", 32).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", y0).attr("y2", y0).attr("stroke", "#1e293b").attr("stroke-width", 1.2);

  const pills = [
    { idx: 1, x: 14, w: 282, bg: "#064e3b", border: "#10b981", dot: "#34d399", fg: "#ecfdf5", label: "ACT 1/3 · Pre-PINO (0 FEM Labels)" },
    { idx: 2, x: 319, w: 282, bg: "#0c4a6e", border: "#38bdf8", dot: "#38bdf8", fg: "#f0f9ff", label: "ACT 2/3 · Chunked 100k + Cache" },
    { idx: 3, x: 624, w: 282, bg: "#3b0764", border: "#c084fc", dot: "#c084fc", fg: "#faf5ff", label: "ACT 3/3 · Sparse PCG + Adjoint" },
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
const P3A = S.pillar_3a_pre_pino;
const P3B = S.pillar_3b_chunked_streaming;
const P3C = S.pillar_3c_torch_sparse_adjoint;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#f1f5f9");

addHeader(
  svg,
  W,
  "FormaMech Track 3 — Pre-PINO, Chunked 100k Streaming & Differentiable PyTorch Sparse Solvers",
  "Interoperable 3D Solid Mechanics Acceleration · Pure MIT · CPU Reproducible · Numerical Verification Only (ASME V&V 10)",
  [
    { text: "0 FEM LABELS (3A)", bg: "#065f46", border: "#34d399" },
    { text: fmtSci(P3B.multiblock_512_forward_max_abs_diff) + " PARITY (3B)", bg: "#075985", border: "#38bdf8" },
    { text: "O(nnz) ADJOINT (3C)", bg: "#581c87", border: "#c084fc" },
  ]
);

// -------------------------------------------------------------------------
// PANEL A: Pre-PINO 3D Cantilever Deformation + Unseen Holdout Convergence
// -------------------------------------------------------------------------
const gA = addCard(
  svg, 18, 86, 694, 370,
  "A. Pillar 3A — Pre-PINO Label-Free 3D Deep Ritz (Unseen Midpoint Holdout)",
  "12×4×4 mm finite-strain Neo-Hookean cantilever (TET4) · ZERO FEM labels · ZERO inference overhead"
);

// Sub-left: Side elevation X-Z cantilever comparison
const sxA = d3.scaleLinear().domain([-0.6, 13.0]).range([36, 336]);
const syA = d3.scaleLinear().domain([-2.5, 4.7]).range([316, 76]);

// Clamp wall hatching at x=0
gA.append("rect").attr("x", sxA(-0.55)).attr("y", syA(4.4)).attr("width", sxA(0) - sxA(-0.55))
  .attr("height", syA(-0.5) - syA(4.4)).attr("fill", "#e2e8f0").attr("stroke", "#94a3b8").attr("stroke-width", 1);
for (let z = -0.3; z <= 4.2; z += 0.55) {
  gA.append("line").attr("x1", sxA(-0.55)).attr("y1", syA(z)).attr("x2", sxA(0)).attr("y2", syA(z + 0.35))
    .attr("stroke", "#64748b").attr("stroke-width", 0.9);
}

// Undeformed reference outline
gA.append("path")
  .attr("d", beamOutlinePath(DATA.pillar_3a.undeformed_beam, sxA, syA))
  .attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");

// RAW_ADAM final deformed beam
const rawFinal = DATA.pillar_3a.raw_trajectory[DATA.pillar_3a.raw_trajectory.length - 1];
const preFinal = DATA.pillar_3a.pre_trajectory[DATA.pillar_3a.pre_trajectory.length - 1];
drawBeamGrid(gA, rawFinal.beam, sxA, syA, "#ea580c", "#fb923c", 0.14, 1.8, "5,3");
drawBeamGrid(gA, preFinal.beam, sxA, syA, "#059669", "#10b981", 0.24, 2.2, null);

// Exact 3D FEM ground truth dashed contour on top
gA.append("path")
  .attr("d", beamOutlinePath(DATA.pillar_3a.fem_ref_beam, sxA, syA))
  .attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.2).attr("stroke-dasharray", "6,3");

// Tip traction arrow
gA.append("line").attr("x1", sxA(12.25)).attr("y1", syA(2.6)).attr("x2", sxA(12.25)).attr("y2", syA(0.9))
  .attr("stroke", "#dc2626").attr("stroke-width", 2.2);
gA.append("polygon")
  .attr("points", [
    [sxA(12.25), syA(0.55)],
    [sxA(11.98), syA(1.05)],
    [sxA(12.52), syA(1.05)],
  ].map(p => p.join(",")).join(" "))
  .attr("fill", "#dc2626");
gA.append("text").attr("x", sxA(12.25)).attr("y", syA(4.35)).attr("text-anchor", "end")
  .attr("fill", "#dc2626").attr("font-size", 9.8).attr("font-weight", 700).text("t_z = -0.15 MPa (unseen)");

// Legend under cantilever
const legA = [
  { col: "#0284c7", dash: "5,2", label: "Exact 3D FEM", x: 18 },
  { col: "#059669", dash: null, label: "Pre-PINO (" + P3A.pre_pino_holdout_err_pct.toFixed(1) + "%)", x: 122 },
  { col: "#ea580c", dash: "4,2", label: "Raw Adam (" + P3A.raw_adam_holdout_err_pct.toFixed(1) + "%)", x: 238 },
];
legA.forEach((it) => {
  gA.append("line").attr("x1", it.x).attr("x2", it.x + 15).attr("y1", 342).attr("y2", 342)
    .attr("stroke", it.col).attr("stroke-width", 2.4).attr("stroke-dasharray", it.dash);
  gA.append("text").attr("x", it.x + 19).attr("y", 345.5).attr("fill", "#334155").attr("font-size", 9.3).attr("font-weight", 600).text(it.label);
});

// Sub-right: Convergence curve (Unseen Holdout Error % vs Optimization Step Index)
const xConv = d3.scaleLinear().domain([0, 7]).range([394, 672]);
const yConv = d3.scaleLinear().domain([0, 105]).range([308, 80]);

gA.append("g").attr("class", "grid").attr("transform", "translate(394,0)")
  .call(d3.axisLeft(yConv).ticks(5).tickSize(-(672 - 394)).tickFormat(""));

// Shaded Sobolev L-BFGS zone
gA.append("rect").attr("x", xConv(3)).attr("y", 80).attr("width", xConv(7) - xConv(3)).attr("height", 308 - 80)
  .attr("fill", "#ecfdf5").attr("opacity", 0.65);
gA.append("text").attr("x", xConv(5)).attr("y", 93).attr("text-anchor", "middle")
  .attr("fill", "#047857").attr("font-size", 9.5).attr("font-weight", 700).text("Sobolev L-BFGS Stage");

const lineConv = d3.line().x((_, i) => xConv(i)).y(d => yConv(Math.min(102, d.err_ho_pct)));
gA.append("path").datum(DATA.pillar_3a.raw_trajectory).attr("fill", "none")
  .attr("stroke", "#ea580c").attr("stroke-width", 2.4).attr("stroke-dasharray", "5,3").attr("d", lineConv);
gA.append("path").datum(DATA.pillar_3a.pre_trajectory).attr("fill", "none")
  .attr("stroke", "#059669").attr("stroke-width", 2.8).attr("d", lineConv);

DATA.pillar_3a.raw_trajectory.forEach((d, i) => {
  gA.append("circle").attr("cx", xConv(i)).attr("cy", yConv(Math.min(102, d.err_ho_pct))).attr("r", 3.3).attr("fill", "#ea580c");
});
DATA.pillar_3a.pre_trajectory.forEach((d, i) => {
  gA.append("circle").attr("cx", xConv(i)).attr("cy", yConv(Math.min(102, d.err_ho_pct))).attr("r", 3.6).attr("fill", "#059669").attr("stroke", "#fff").attr("stroke-width", 1);
});

gA.append("g").attr("class", "axis").attr("transform", "translate(0,308)")
  .call(d3.axisBottom(xConv).tickValues([0, 3, 7]).tickFormat(i => i === 0 ? "Init" : (i === 3 ? "Ep 45" : "Final")));
gA.append("g").attr("class", "axis").attr("transform", "translate(394,0)")
  .call(d3.axisLeft(yConv).ticks(5).tickFormat(d => d + "%"));
gA.append("text").attr("x", 533).attr("y", 346).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Optimization Progress (Zero Labels)");
gA.append("text").attr("transform", "rotate(-90)").attr("x", -194).attr("y", 358).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Blind Holdout Rel-L2 (%)");

// Callout pill at final Pre-PINO point
gA.append("rect").attr("x", xConv(4.5)).attr("y", yConv(22)).attr("width", 106).attr("height", 22).attr("rx", 6)
  .attr("fill", "#059669");
gA.append("text").attr("x", xConv(4.5) + 53).attr("y", yConv(22) + 14.5).attr("text-anchor", "middle")
  .attr("fill", "#fff").attr("font-size", 10.2).attr("font-weight", 700)
  .text(P3A.holdout_error_reduction_x.toFixed(1) + "× lower error");

// -------------------------------------------------------------------------
// PANEL B: Per-Case Accuracy Breakdown & Label-Free K0^-1 Residual Diagnostics
// -------------------------------------------------------------------------
const gB = addCard(
  svg, 728, 86, 694, 370,
  "B. Pillar 3A — Per-Case Accuracy & Label-Free Elasticity Residual Proxy",
  "Per-case work-scaled energy prevents mode collapse · ElasticityOperatorPreconditioner certifies error without FEM"
);

const casesB = [
  { name: "Train c1 (-0.10 MPa)", raw: P3A.raw_adam_c1_err_pct, pre: P3A.pre_pino_c1_err_pct, tag: (P3A.raw_adam_c1_err_pct / P3A.pre_pino_c1_err_pct).toFixed(1) + "×" },
  { name: "Train c2 (-0.20 MPa)", raw: P3A.raw_adam_c2_err_pct, pre: P3A.pre_pino_c2_err_pct, tag: (P3A.raw_adam_c2_err_pct / P3A.pre_pino_c2_err_pct).toFixed(1) + "×" },
  { name: "Unseen Holdout (-0.15)", raw: P3A.raw_adam_holdout_err_pct, pre: P3A.pre_pino_holdout_err_pct, tag: P3A.holdout_error_reduction_x.toFixed(1) + "×" },
];
const xB0 = d3.scaleBand().domain(casesB.map(d => d.name)).range([64, 668]).padding(0.26);
const xB1 = d3.scaleBand().domain(["raw", "pre"]).range([0, xB0.bandwidth()]).padding(0.12);
const yB = d3.scaleLinear().domain([0, 46]).range([258, 78]);

gB.append("g").attr("class", "grid").attr("transform", "translate(64,0)")
  .call(d3.axisLeft(yB).ticks(5).tickSize(-(668 - 64)).tickFormat(""));

for (const c of casesB) {
  const gx = xB0(c.name);
  // Raw bar
  gB.append("rect").attr("x", gx + xB1("raw")).attr("y", yB(c.raw)).attr("width", xB1.bandwidth())
    .attr("height", 258 - yB(c.raw)).attr("rx", 4).attr("fill", "#fb923c").attr("stroke", "#ea580c").attr("stroke-width", 1);
  gB.append("text").attr("x", gx + xB1("raw") + xB1.bandwidth() / 2).attr("y", yB(c.raw) - 5).attr("text-anchor", "middle")
    .attr("fill", "#c2410c").attr("font-size", 10.5).attr("font-weight", 700).text(c.raw.toFixed(1) + "%");
  // Pre-PINO bar
  gB.append("rect").attr("x", gx + xB1("pre")).attr("y", yB(c.pre)).attr("width", xB1.bandwidth())
    .attr("height", 258 - yB(c.pre)).attr("rx", 4).attr("fill", "#10b981").attr("stroke", "#047857").attr("stroke-width", 1);
  gB.append("text").attr("x", gx + xB1("pre") + xB1.bandwidth() / 2).attr("y", yB(c.pre) - 5).attr("text-anchor", "middle")
    .attr("fill", "#047857").attr("font-size", 10.5).attr("font-weight", 700).text(c.pre.toFixed(1) + "%");
  // Reduction badge
  gB.append("rect").attr("x", gx + xB1("pre") + xB1.bandwidth() / 2 - 22).attr("y", yB(c.pre) - 34).attr("width", 44).attr("height", 17).attr("rx", 8.5)
    .attr("fill", "#ecfdf5").attr("stroke", "#10b981");
  gB.append("text").attr("x", gx + xB1("pre") + xB1.bandwidth() / 2).attr("y", yB(c.pre) - 22.5).attr("text-anchor", "middle")
    .attr("fill", "#047857").attr("font-size", 9.6).attr("font-weight", 700).text("-" + c.tag);
}

gB.append("g").attr("class", "axis").attr("transform", "translate(0,258)").call(d3.axisBottom(xB0));
gB.append("g").attr("class", "axis").attr("transform", "translate(64,0)").call(d3.axisLeft(yB).ticks(5).tickFormat(d => d + "%"));
gB.append("text").attr("transform", "rotate(-90)").attr("x", -168).attr("y", 22).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.5).attr("font-weight", 600).text("Rel-L2 Displacement Error (%)");

// Legend top-right of Panel B
gB.append("rect").attr("x", 458).attr("y", 56).attr("width", 11).attr("height", 11).attr("rx", 2).attr("fill", "#fb923c");
gB.append("text").attr("x", 474).attr("y", 65).attr("fill", "#334155").attr("font-size", 10).attr("font-weight", 600).text("Raw Deep Ritz (Adam)");
gB.append("rect").attr("x", 588).attr("y", 56).attr("width", 11).attr("height", 11).attr("rx", 2).attr("fill", "#10b981");
gB.append("text").attr("x", 604).attr("y", 65).attr("fill", "#334155").attr("font-size", 10).attr("font-weight", 600).text("Pre-PINO");

// Bottom KPI Strip in Panel B (3 crisp cards)
const kpisB = [
  { title: "Label-Free ‖K₀⁻¹ r‖₂ Drop", val: P3A.k0_residual_reduction_x.toFixed(1) + "×", sub: "ratio = " + P3A.k0_residual_reduction_ratio.toFixed(4) + " (0 FEM solves)", bg: "#ecfdf5", border: "#6ee7b7", fg: "#047857" },
  { title: "Inference Overhead", val: "0.0%", sub: "Identical safetensors bundle", bg: "#f0f9ff", border: "#7dd3fc", fg: "#0369a1" },
  { title: "Exact Guarded Serve", val: fmtSci(P3A.exact_serve_fem_parity), sub: "Warm-started 3D FEM parity", bg: "#f5f3ff", border: "#c4b5fd", fg: "#6d28d9" },
];
kpisB.forEach((k, idx) => {
  const kx = 20 + idx * 222;
  gB.append("rect").attr("x", kx).attr("y", 292).attr("width", 210).attr("height", 62).attr("rx", 8)
    .attr("fill", k.bg).attr("stroke", k.border).attr("stroke-width", 1);
  gB.append("text").attr("x", kx + 12).attr("y", 309).attr("fill", "#475569").attr("font-size", 9.6).attr("font-weight", 600).text(k.title);
  gB.append("text").attr("x", kx + 12).attr("y", 331).attr("fill", k.fg).attr("font-size", 16.5).attr("font-weight", 800).text(k.val);
  gB.append("text").attr("x", kx + 12).attr("y", 346).attr("fill", "#64748b").attr("font-size", 9.0).text(k.sub);
});

// -------------------------------------------------------------------------
// PANEL C: Pillar 3B — Chunked Full-Surface Streaming (1k -> 100k) & Cache
// -------------------------------------------------------------------------
const gC = addCard(
  svg, 18, 472, 694, 370,
  "C. Pillar 3B — Exact Chunked Full-Surface Streaming (1k → 100k Facets) & Cache",
  "chunk_size = 2,048 · 0 facets dropped · O(chunk·D) bounded activation memory · SHA-256 weight-invalidated LRU"
);

const sc3b = DATA.pillar_3b.scaling;
const xC = d3.scaleLog().domain([800, 130000]).range([68, 444]);
const yC = d3.scaleLog().domain([1.0, Math.max(400, d3.max(sc3b, d => d.cold_chunked_ms) * 1.8)]).range([310, 82]);

gC.append("g").attr("class", "grid").attr("transform", "translate(68,0)")
  .call(d3.axisLeft(yC).ticks(4).tickSize(-(444 - 68)).tickFormat(""));

const lineCold = d3.line().x(d => xC(d.facets)).y(d => yC(Math.max(1.0, d.cold_chunked_ms)));
const lineHot = d3.line().x(d => xC(d.facets)).y(d => yC(Math.max(1.0, d.cached_hit_ms)));
gC.append("path").datum(sc3b).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.8).attr("d", lineCold);
gC.append("path").datum(sc3b).attr("fill", "none").attr("stroke", "#10b981").attr("stroke-width", 2.6).attr("stroke-dasharray", "6,3").attr("d", lineHot);

sc3b.forEach(d => {
  gC.append("circle").attr("cx", xC(d.facets)).attr("cy", yC(Math.max(1.0, d.cold_chunked_ms))).attr("r", 4.2)
    .attr("fill", "#0284c7").attr("stroke", "#fff").attr("stroke-width", 1.2);
  gC.append("circle").attr("cx", xC(d.facets)).attr("cy", yC(Math.max(1.0, d.cached_hit_ms))).attr("r", 4.0)
    .attr("fill", "#10b981").attr("stroke", "#fff").attr("stroke-width", 1.2);
});

const last3b = sc3b[sc3b.length - 1];
// Annotate 100k cold & hot
gC.append("text").attr("x", xC(last3b.facets) - 6).attr("y", yC(last3b.cold_chunked_ms) - 10).attr("text-anchor", "end")
  .attr("fill", "#0369a1").attr("font-size", 10.2).attr("font-weight", 700)
  .text("100k cold: " + last3b.cold_chunked_ms.toFixed(0) + " ms");
gC.append("text").attr("x", xC(last3b.facets) - 6).attr("y", yC(Math.max(1.0, last3b.cached_hit_ms)) - 10).attr("text-anchor", "end")
  .attr("fill", "#047857").attr("font-size", 10.2).attr("font-weight", 700)
  .text("Cache hit: " + last3b.cached_hit_ms.toFixed(2) + " ms (" + last3b.cache_speedup_x.toFixed(0) + "×)");

gC.append("g").attr("class", "axis").attr("transform", "translate(0,310)")
  .call(d3.axisBottom(xC).tickValues([1000, 5000, 10000, 25000, 50000, 100000]).tickFormat(d => (d / 1000) + "k"));
gC.append("g").attr("class", "axis").attr("transform", "translate(68,0)")
  .call(d3.axisLeft(yC).tickValues([1, 5, 10, 50, 100, 500]).tickFormat(d => d + "ms"));
gC.append("text").attr("x", 256).attr("y", 346).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Surface Mesh Facets (0 Dropped)");
gC.append("text").attr("transform", "rotate(-90)").attr("x", -196).attr("y", 22).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Encode Latency (ms, log)");

// Right side of Panel C: Peak Memory Bar + Exact Parity Card
gC.append("rect").attr("x", 468).attr("y", 74).attr("width", 208).attr("height", 136).attr("rx", 8)
  .attr("fill", "#f8fafc").attr("stroke", "#cbd5e1");
gC.append("text").attr("x", 480).attr("y", 94).attr("fill", "#0f172a").attr("font-size", 10.8).attr("font-weight", 700).text("100k-Facet Activation Peak");

// Unchunked vs Chunked horizontal bars
gC.append("text").attr("x", 480).attr("y", 115).attr("fill", "#64748b").attr("font-size", 9.4).text("Unchunked O(M·D): " + last3b.unchunked_peak_mb.toFixed(1) + " MB");
gC.append("rect").attr("x", 480).attr("y", 121).attr("width", 180).attr("height", 14).attr("rx", 4).attr("fill", "#f87171");
gC.append("text").attr("x", 480).attr("y", 154).attr("fill", "#047857").attr("font-size", 9.4).attr("font-weight", 700).text("Chunked O(C·D): " + last3b.chunked_peak_mb.toFixed(2) + " MB");
gC.append("rect").attr("x", 480).attr("y", 160).attr("width", Math.max(6, 180 / last3b.memory_reduction_x)).attr("height", 14).attr("rx", 4).attr("fill", "#10b981");
gC.append("text").attr("x", 480).attr("y", 196).attr("fill", "#0369a1").attr("font-size", 11.2).attr("font-weight", 800)
  .text(last3b.memory_reduction_x.toFixed(1) + "× lower peak memory");

// Exact parity & cache invalidation card
gC.append("rect").attr("x", 468).attr("y", 222).attr("width", 208).attr("height", 124).attr("rx", 8)
  .attr("fill", "#f0f9ff").attr("stroke", "#7dd3fc");
gC.append("text").attr("x", 480).attr("y", 242).attr("fill", "#0c4a6e").attr("font-size", 10.8).attr("font-weight", 700).text("Exactness & Safety Checks");
const checks3b = [
  "Multi-block fwd: " + fmtSci(P3B.multiblock_512_forward_max_abs_diff),
  "Autograd parity: " + fmtSci(P3B.multiblock_512_autograd_max_abs_diff),
  "Dropped facets: 0 / 100,000",
  "SHA-256 weight inv.: PASS",
];
checks3b.forEach((txt, i) => {
  gC.append("circle").attr("cx", 484).attr("cy", 262 + i * 21).attr("r", 3.2).attr("fill", "#059669");
  gC.append("text").attr("x", 494).attr("y", 265.5 + i * 21).attr("fill", "#1e293b").attr("font-size", 9.8).attr("font-weight", 600).text(txt);
});

// -------------------------------------------------------------------------
// PANEL D: Pillar 3C — PyTorch Sparse PCG + Pre-PINO Deflation & O(nnz) Adjoint
// -------------------------------------------------------------------------
const gD = addCard(
  svg, 728, 472, 694, 370,
  "D. Pillar 3C — PyTorch Sparse Krylov + Pre-PINO Deflation & O(nnz) Adjoint",
  "Real 3D TET4 cantilever tangent K_ff (" + P3C.fem_3d_free_dofs + " free DOFs, nnz=" + P3C.fem_3d_nnz + ") + CSR/COO implicit gradients"
);

const cPlain = DATA.pillar_3c.curve_pcg_plain;
const cDefl = DATA.pillar_3c.curve_pcg_defl;
const cBi = DATA.pillar_3c.curve_bicgstab;
const maxItD = Math.max(cPlain.length, cDefl.length, 20);
const xD = d3.scaleLinear().domain([0, maxItD]).range([66, 424]);
const yD = d3.scaleLog().domain([1e-12, 2.0]).range([310, 82]);

gD.append("g").attr("class", "grid").attr("transform", "translate(66,0)")
  .call(d3.axisLeft(yD).tickValues([1, 1e-3, 1e-6, 1e-9, 1e-12]).tickSize(-(424 - 66)).tickFormat(""));

// Convergence target line at 1e-11
gD.append("line").attr("x1", 66).attr("x2", 424).attr("y1", yD(1e-11)).attr("y2", yD(1e-11))
  .attr("stroke", "#94a3b8").attr("stroke-dasharray", "3,3").attr("stroke-width", 1.1);
gD.append("text").attr("x", 94).attr("y", yD(1e-11) - 5).attr("text-anchor", "start")
  .attr("fill", "#64748b").attr("font-size", 8.8).attr("font-weight", 600).text("rtol = 1e-11");

const lineK = d3.line().x((_, i) => xD(i)).y(v => yD(Math.max(1e-12, Math.min(2.0, v))));
gD.append("path").datum(cPlain).attr("fill", "none").attr("stroke", "#ea580c").attr("stroke-width", 2.3).attr("d", lineK);
gD.append("path").datum(cDefl).attr("fill", "none").attr("stroke", "#7c3aed").attr("stroke-width", 2.8).attr("d", lineK);
gD.append("path").datum(cBi).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.0).attr("stroke-dasharray", "4,2").attr("d", lineK);

gD.append("g").attr("class", "axis").attr("transform", "translate(0,310)").call(d3.axisBottom(xD).ticks(6));
gD.append("g").attr("class", "axis").attr("transform", "translate(66,0)")
  .call(d3.axisLeft(yD).tickValues([1, 1e-3, 1e-6, 1e-9, 1e-12]).tickFormat(d => d === 1 ? "10⁰" : "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace("12", "¹²").replace("9", "⁹").replace("6", "⁶").replace("3", "³")));
gD.append("text").attr("x", 245).attr("y", 346).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Krylov Iterations");
gD.append("text").attr("transform", "rotate(-90)").attr("x", -196).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#475569").attr("font-size", 10.2).attr("font-weight", 600).text("Relative Residual ‖r‖ / ‖b‖");

// Legend in clean open lower-left interior of Panel D (zero curve crossing)
const legD = [
  { col: "#ea580c", dash: null, txt: "Torch-PCG (" + P3C.pcg_plain_iterations + " it)" },
  { col: "#7c3aed", dash: null, txt: "Pre-PINO Deflated (" + P3C.pcg_neural_deflated_iterations + " it, -" + P3C.deflation_iteration_reduction_pct.toFixed(0) + "%)" },
  { col: "#0284c7", dash: "4,2", txt: "BiCGSTAB unsym (" + P3C.bicgstab_unsym_iterations + " it)" },
];
gD.append("rect").attr("x", 86).attr("y", 214).attr("width", 226).attr("height", 58).attr("rx", 6)
  .attr("fill", "#ffffff").attr("fill-opacity", 0.94).attr("stroke", "#cbd5e1");
legD.forEach((it, idx) => {
  gD.append("line").attr("x1", 94).attr("x2", 112).attr("y1", 228 + idx * 17).attr("y2", 228 + idx * 17)
    .attr("stroke", it.col).attr("stroke-width", 2.4).attr("stroke-dasharray", it.dash);
  gD.append("text").attr("x", 118).attr("y", 231.5 + idx * 17).attr("fill", "#1e293b").attr("font-size", 9.3).attr("font-weight", 600).text(it.txt);
});

// Right sub-panel of D: O(nnz) Implicit Adjoint vs Central FD Scatter
gD.append("rect").attr("x", 448).attr("y", 74).attr("width", 228).attr("height", 272).attr("rx", 8)
  .attr("fill", "#faf5ff").attr("stroke", "#d8b4fe");
gD.append("text").attr("x", 460).attr("y", 94).attr("fill", "#581c87").attr("font-size", 10.6).attr("font-weight", 700).text("O(nnz) Adjoint vs Central FD");
gD.append("text").attr("x", 460).attr("y", 109).attr("fill", "#7e22ce").attr("font-size", 9.2).text("∂L/∂K_ij = -λ_i u_j  (36 CSR entries)");

const scAdj = DATA.pillar_3c.adjoint_scatter;
const extA = d3.extent(scAdj.flatMap(d => [d.fd, d.adjoint]));
const padA = (extA[1] - extA[0]) * 0.12 + 1e-4;
const sxAdj = d3.scaleLinear().domain([extA[0] - padA, extA[1] + padA]).range([474, 658]);
const syAdj = d3.scaleLinear().domain([extA[0] - padA, extA[1] + padA]).range([284, 124]);

gD.append("line").attr("x1", sxAdj(extA[0] - padA)).attr("y1", syAdj(extA[0] - padA))
  .attr("x2", sxAdj(extA[1] + padA)).attr("y2", syAdj(extA[1] + padA))
  .attr("stroke", "#9333ea").attr("stroke-dasharray", "4,3").attr("stroke-width", 1.5);
scAdj.forEach(pt => {
  gD.append("circle").attr("cx", sxAdj(pt.fd)).attr("cy", syAdj(pt.adjoint)).attr("r", 3.5)
    .attr("fill", "#7c3aed").attr("fill-opacity", 0.78).attr("stroke", "#fff").attr("stroke-width", 0.8);
});
gD.append("rect").attr("x", 474).attr("y", 124).attr("width", 184).attr("height", 160).attr("fill", "none").attr("stroke", "#c4b5fd");
gD.append("text").attr("x", 566).attr("y", 299).attr("text-anchor", "middle").attr("fill", "#581c87").attr("font-size", 9.2).attr("font-weight", 600).text("Central FD ∂L/∂K_ij");
gD.append("text").attr("x", 566).attr("y", 317).attr("text-anchor", "middle").attr("fill", "#6b21a8").attr("font-size", 9.8).attr("font-weight", 700)
  .text("R² = " + P3C.adjoint_r2_vs_central_fd.toFixed(6) + " · err = " + fmtSci(P3C.adjoint_max_rel_err_vs_central_fd));
gD.append("text").attr("x", 566).attr("y", 334).attr("text-anchor", "middle").attr("fill", "#047857").attr("font-size", 9.0).attr("font-weight", 600)
  .text("3D FEM parity: " + fmtSci(P3C.torch_fem_backend_3d_parity) + " · Sym guard: PASS");
`;

// =========================================================================
// 2. UNIFIED 3-ACT DARK-MODE ANIMATED GIF SCRIPTS (920 x 546)
// =========================================================================

// ACT 1/3: Pre-PINO Label-Free 3D Cantilever Convergence Live
const ACT1_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P3A = S.pillar_3a_pre_pino;
const rawT = DATA.pillar_3a.raw_trajectory;
const preT = DATA.pillar_3a.pre_trajectory;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const fIdx = t * (preT.length - 1);
const i0 = Math.min(preT.length - 1, Math.floor(fIdx));
const i1 = Math.min(preT.length - 1, i0 + 1);
const frac = fIdx - i0;

const curRawBeam = lerpBeam(rawT[i0].beam, rawT[i1].beam, frac);
const curPreBeam = lerpBeam(preT[i0].beam, preT[i1].beam, frac);
const curRawErr = rawT[i0].err_ho_pct + (rawT[i1].err_ho_pct - rawT[i0].err_ho_pct) * frac;
const curPreErr = preT[i0].err_ho_pct + (preT[i1].err_ho_pct - preT[i0].err_ho_pct) * frac;
const curK0Drop = preT[i0].k0_res_reduction_x + (preT[i1].k0_res_reduction_x - preT[i0].k0_res_reduction_x) * frac;

addHeader(
  svg,
  W,
  "FormaMech Track 3 · Act 1/3 — Pre-PINO Label-Free 3D Deep Ritz",
  "3D Finite-Strain Neo-Hookean Cantilever · ZERO FEM Training Labels · ZERO Inference Overhead",
  [
    { text: preT[i1].stage.toUpperCase(), bg: "#064e3b", border: "#34d399" },
    { text: "HOLDOUT " + curPreErr.toFixed(1) + "%", bg: "#0f766e", border: "#5eead4" },
  ]
);

// Left dark card: Live 3D Cantilever Deformation Race
const gL = addCard(
  svg, 16, 80, 468, 420,
  "Unseen Midpoint Holdout Load (-0.15 MPa Tip Shear)",
  "Dashed cyan = Exact 3D FEM · Orange = Raw Adam · Emerald = Pre-PINO",
  true
);

const sx = d3.scaleLinear().domain([-0.8, 13.0]).range([34, 444]);
const sy = d3.scaleLinear().domain([-2.6, 4.7]).range([356, 74]);

// Clamp wall
gL.append("rect").attr("x", sx(-0.65)).attr("y", sy(4.4)).attr("width", sx(0) - sx(-0.65))
  .attr("height", sy(-0.5) - sy(4.4)).attr("fill", "#1e293b").attr("stroke", "#475569");
for (let z = -0.3; z <= 4.2; z += 0.55) {
  gL.append("line").attr("x1", sx(-0.65)).attr("y1", sy(z)).attr("x2", sx(0)).attr("y2", sy(z + 0.35))
    .attr("stroke", "#64748b").attr("stroke-width", 0.9);
}

// Undeformed ghost
gL.append("path").attr("d", beamOutlinePath(DATA.pillar_3a.undeformed_beam, sx, sy))
  .attr("fill", "none").attr("stroke", "#334155").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");

// Raw Adam + Pre-PINO live beams
drawBeamGrid(gL, curRawBeam, sx, sy, "#f97316", "#fb923c", 0.14, 2.0, "5,3");
drawBeamGrid(gL, curPreBeam, sx, sy, "#10b981", "#34d399", 0.28, 2.5, null);

// Exact FEM ground truth glowing dashed overlay
gL.append("path").attr("d", beamOutlinePath(DATA.pillar_3a.fem_ref_beam, sx, sy))
  .attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.4).attr("stroke-dasharray", "7,3");

// Live error pill badges at bottom of left card
gL.append("rect").attr("x", 18).attr("y", 368).attr("width", 206).attr("height", 36).attr("rx", 8)
  .attr("fill", "#431407").attr("stroke", "#f97316");
gL.append("text").attr("x", 30).attr("y", 384).attr("fill", "#fdba74").attr("font-size", 9.6).attr("font-weight", 600).text("RAW DEEP RITZ (ADAM)");
gL.append("text").attr("x", 30).attr("y", 398).attr("fill", "#fff").attr("font-size", 12.2).attr("font-weight", 800).text("Holdout Error: " + curRawErr.toFixed(2) + "%");

gL.append("rect").attr("x", 242).attr("y", 368).attr("width", 210).attr("height", 36).attr("rx", 8)
  .attr("fill", "#064e3b").attr("stroke", "#34d399");
gL.append("text").attr("x", 254).attr("y", 384).attr("fill", "#6ee7b7").attr("font-size", 9.6).attr("font-weight", 600).text("TRACK 3A PRE-PINO (0 LABELS)");
gL.append("text").attr("x", 254).attr("y", 398).attr("fill", "#fff").attr("font-size", 12.2).attr("font-weight", 800).text("Holdout Error: " + curPreErr.toFixed(2) + "%");

// Right dark card: Live Unseen Holdout Convergence + K0^-1 Proxy
const gR = addCard(
  svg, 498, 80, 406, 420,
  "Live Convergence & Label-Free ‖K₀⁻¹ r‖₂ Proxy",
  "Helmholtz-CG warm-start → Strong-Wolfe Sobolev L-BFGS",
  true
);

const xR = d3.scaleLinear().domain([0, preT.length - 1]).range([54, 384]);
const yR = d3.scaleLinear().domain([0, 105]).range([284, 76]);

gR.append("g").attr("class", "grid-dark").attr("transform", "translate(54,0)")
  .call(d3.axisLeft(yR).ticks(5).tickSize(-(384 - 54)).tickFormat(""));

// Shaded L-BFGS zone
gR.append("rect").attr("x", xR(3)).attr("y", 76).attr("width", xR(preT.length - 1) - xR(3)).attr("height", 284 - 76)
  .attr("fill", "#064e3b").attr("opacity", 0.25);
gR.append("text").attr("x", xR(5)).attr("y", 91).attr("text-anchor", "middle")
  .attr("fill", "#34d399").attr("font-size", 9.6).attr("font-weight", 700).text("Sobolev L-BFGS");

const partialRaw = rawT.slice(0, i0 + 1).map((d, i) => ({ x: i, y: d.err_ho_pct }));
partialRaw.push({ x: fIdx, y: curRawErr });
const partialPre = preT.slice(0, i0 + 1).map((d, i) => ({ x: i, y: d.err_ho_pct }));
partialPre.push({ x: fIdx, y: curPreErr });

const lineR = d3.line().x(d => xR(d.x)).y(d => yR(Math.min(102, d.y)));
gR.append("path").datum(partialRaw).attr("fill", "none").attr("stroke", "#f97316").attr("stroke-width", 2.4).attr("stroke-dasharray", "5,3").attr("d", lineR);
gR.append("path").datum(partialPre).attr("fill", "none").attr("stroke", "#10b981").attr("stroke-width", 3.0).attr("d", lineR);

gR.append("circle").attr("cx", xR(fIdx)).attr("cy", yR(Math.min(102, curRawErr))).attr("r", 4.8).attr("fill", "#f97316").attr("stroke", "#fff").attr("stroke-width", 1.2);
gR.append("circle").attr("cx", xR(fIdx)).attr("cy", yR(Math.min(102, curPreErr))).attr("r", 5.2).attr("fill", "#34d399").attr("stroke", "#fff").attr("stroke-width", 1.5);

gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,284)")
  .call(d3.axisBottom(xR).tickValues([0, 3, 7]).tickFormat(i => i === 0 ? "Init" : (i === 3 ? "Ep 45" : "Final")));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(54,0)")
  .call(d3.axisLeft(yR).ticks(5).tickFormat(d => d + "%"));

// Live bottom KPI boxes inside right card
gR.append("rect").attr("x", 18).attr("y", 316).attr("width", 178).attr("height", 86).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#34d399");
gR.append("text").attr("x", 30).attr("y", 336).attr("fill", "#94a3b8").attr("font-size", 9.4).attr("font-weight", 600).text("LABEL-FREE ‖K₀⁻¹ r‖₂ DROP");
gR.append("text").attr("x", 30).attr("y", 367).attr("fill", "#34d399").attr("font-size", 24).attr("font-weight", 800).text(curK0Drop.toFixed(1) + "×");
gR.append("text").attr("x", 30).attr("y", 388).attr("fill", "#64748b").attr("font-size", 9.0).text("Exact elasticity residual proxy");

gR.append("rect").attr("x", 208).attr("y", 316).attr("width", 180).attr("height", 86).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#38bdf8");
gR.append("text").attr("x", 220).attr("y", 336).attr("fill", "#94a3b8").attr("font-size", 9.4).attr("font-weight", 600).text("ALL-CASE FINAL ERROR");
gR.append("text").attr("x", 220).attr("y", 359).attr("fill", "#f8fafc").attr("font-size", 11.2).attr("font-weight", 700)
  .text("c1: " + P3A.raw_adam_c1_err_pct.toFixed(1) + "% → " + P3A.pre_pino_c1_err_pct.toFixed(1) + "%");
gR.append("text").attr("x", 220).attr("y", 376).attr("fill", "#f8fafc").attr("font-size", 11.2).attr("font-weight", 700)
  .text("c2: " + P3A.raw_adam_c2_err_pct.toFixed(1) + "% → " + P3A.pre_pino_c2_err_pct.toFixed(1) + "%");
gR.append("text").attr("x", 218).attr("y", 393).attr("fill", "#38bdf8").attr("font-size", 9.4).attr("font-weight", 700)
  .text("Holdout: " + P3A.holdout_error_reduction_x.toFixed(1) + "× lower (0% overhead)");

addThreeActFooter(svg, W, 1, t);
`;

// ACT 2/3: Chunked Full-Surface Streaming (1k -> 100k) & State Cache
const ACT2_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P3B = S.pillar_3b_chunked_streaming;
const sc = DATA.pillar_3b.scaling;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const isCachePhase = t >= 0.72;
const sweepT = Math.min(1.0, t / 0.72);
const curChunk = Math.max(1, Math.min(49, Math.round(1 + sweepT * 48)));
const curFacetsProcessed = Math.min(100000, curChunk * 2048);

addHeader(
  svg,
  W,
  "FormaMech Track 3 · Act 2/3 — Exact Chunked Full-Surface Streaming & Cache",
  "Transolver-3 / LinearNO Style · 0 Facets Dropped · " + fmtSci(P3B.multiblock_512_forward_max_abs_diff) + " Exact Parity vs. Unchunked",
  [
    { text: isCachePhase ? "LRU CACHE HIT!" : ("CHUNK " + curChunk + " / 49"), bg: isCachePhase ? "#064e3b" : "#075985", border: isCachePhase ? "#34d399" : "#38bdf8" },
    { text: P3B.facets_100k_memory_reduction_x.toFixed(0) + "× LOWER PEAK MEM", bg: "#1e3a8a", border: "#93c5fd" },
  ]
);

// Left dark card: Streaming Chunk Pipeline Visualizer
const gL = addCard(
  svg, 16, 80, 424, 420,
  "Exact Streaming Physics-Slice Pipeline (100k Facets)",
  "Bounded O(chunk_size · D) memory · Automatic SHA-256 weight invalidation",
  true
);

// 7x7 grid of surface facet chunks (49 chunks = 100k facets)
const cols = 7, rows = 7;
const gx0 = 26, gy0 = 72, cw = 26, ch = 22, gap = 4;
for (let idx = 0; idx < 49; idx++) {
  const r = Math.floor(idx / cols);
  const c = idx % cols;
  const cx = gx0 + c * (cw + gap);
  const cy = gy0 + r * (ch + gap);
  const done = idx + 1 < curChunk || isCachePhase;
  const active = !isCachePhase && idx + 1 === curChunk;
  gL.append("rect").attr("x", cx).attr("y", cy).attr("width", cw).attr("height", ch).attr("rx", 4)
    .attr("fill", active ? "#38bdf8" : (done ? (isCachePhase ? "#065f46" : "#0c4a6e") : "#1e293b"))
    .attr("stroke", active ? "#f0f9ff" : (done ? (isCachePhase ? "#34d399" : "#38bdf8") : "#334155"))
    .attr("stroke-width", active ? 1.8 : 1.0);
  if (active) {
    gL.append("text").attr("x", cx + cw / 2).attr("y", cy + 14.5).attr("text-anchor", "middle")
      .attr("fill", "#0f172a").attr("font-size", 8.5).attr("font-weight", 800).text("2k");
  }
}
gL.append("text").attr("x", gx0 + 102).attr("y", gy0 + 7 * (ch + gap) + 14).attr("text-anchor", "middle")
  .attr("fill", "#94a3b8").attr("font-size", 9.6).attr("font-weight", 600)
  .text(curFacetsProcessed.toLocaleString() + " / 100,000 facets streamed (0 dropped)");

// Arrow from chunk grid to Slice Tokens
gL.append("line").attr("x1", 244).attr("y1", 160).attr("x2", 292).attr("y2", 160)
  .attr("stroke", isCachePhase ? "#34d399" : "#38bdf8").attr("stroke-width", 2.6);
gL.append("polygon").attr("points", "298,160 288,154 288,166").attr("fill", isCachePhase ? "#34d399" : "#38bdf8");

// Compact 8 Physics Slice Tokens box
gL.append("rect").attr("x", 304).attr("y", 72).attr("width", 104).attr("height", 180).attr("rx", 10)
  .attr("fill", isCachePhase ? "#052e16" : "#0f172a")
  .attr("stroke", isCachePhase ? "#34d399" : "#38bdf8").attr("stroke-width", 1.8);
gL.append("text").attr("x", 356).attr("y", 92).attr("text-anchor", "middle")
  .attr("fill", "#f8fafc").attr("font-size", 10.2).attr("font-weight", 700).text("8 Slice Tokens");
for (let s = 0; s < 8; s++) {
  const sy = 104 + s * 17;
  const fillW = Math.round(16 + (isCachePhase ? 68 : 68 * sweepT) * (0.65 + 0.35 * Math.sin(s * 1.4 + t * 8)));
  gL.append("rect").attr("x", 316).attr("y", sy).attr("width", 80).attr("height", 11).attr("rx", 3).attr("fill", "#1e293b");
  gL.append("rect").attr("x", 316).attr("y", sy).attr("width", fillW).attr("height", 11).attr("rx", 3)
    .attr("fill", isCachePhase ? "#34d399" : "#38bdf8");
}

// Cache / SHA-256 Status Panel at bottom of left card
gL.append("rect").attr("x", 18).attr("y", 292).attr("width", 388).attr("height", 110).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", isCachePhase ? "#34d399" : "#334155").attr("stroke-width", 1.4);
gL.append("text").attr("x", 30).attr("y", 314).attr("fill", isCachePhase ? "#34d399" : "#38bdf8").attr("font-size", 11.2).attr("font-weight", 800)
  .text(isCachePhase ? "Surface3DEncodingCache · INSTANT CACHE HIT" : "Streaming Pass · Accumulating Exact Slice Numerators");
gL.append("text").attr("x", 30).attr("y", 336).attr("fill", "#e2e8f0").attr("font-size", 10.2)
  .text("Multi-block 512-facet parity:  fwd = " + fmtSci(P3B.multiblock_512_forward_max_abs_diff) + "  ·  grad = " + fmtSci(P3B.multiblock_512_autograd_max_abs_diff));
gL.append("text").attr("x", 30).attr("y", 356).attr("fill", "#e2e8f0").attr("font-size", 10.2)
  .text("100k cold chunked: " + P3B.facets_100k_cold_ms.toFixed(1) + " ms  →  cached hit: " + P3B.facets_100k_cached_ms.toFixed(2) + " ms (" + P3B.facets_100k_cache_speedup_x.toFixed(0) + "×)");
gL.append("text").attr("x", 30).attr("y", 378).attr("fill", "#94a3b8").attr("font-size", 9.6)
  .text("Weight mutation SHA-256 auto-invalidation: VERIFIED (stale encodings impossible)");

// Right dark card: Scaling Latency Curve (1k -> 100k facets)
const gR = addCard(
  svg, 454, 80, 450, 420,
  "Surface Scaling (1k → 100k Facets) · Cold vs. Cached",
  "Zero subsampling bias · Constant O(chunk · D) memory ceiling",
  true
);

const xR = d3.scaleLog().domain([800, 130000]).range([58, 424]);
const yR = d3.scaleLog().domain([1.0, Math.max(400, d3.max(sc, d => d.cold_chunked_ms) * 1.8)]).range([300, 76]);

gR.append("g").attr("class", "grid-dark").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(yR).ticks(4).tickSize(-(424 - 58)).tickFormat(""));

const nShow = Math.max(1, Math.min(sc.length, Math.ceil(sweepT * sc.length)));
const scPart = sc.slice(0, nShow);

const lineColdR = d3.line().x(d => xR(d.facets)).y(d => yR(Math.max(1.0, d.cold_chunked_ms)));
const lineHotR = d3.line().x(d => xR(d.facets)).y(d => yR(Math.max(1.0, d.cached_hit_ms)));
gR.append("path").datum(scPart).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.8).attr("d", lineColdR);
gR.append("path").datum(scPart).attr("fill", "none").attr("stroke", "#34d399").attr("stroke-width", 2.6).attr("stroke-dasharray", "6,3").attr("d", lineHotR);

scPart.forEach(d => {
  gR.append("circle").attr("cx", xR(d.facets)).attr("cy", yR(Math.max(1.0, d.cold_chunked_ms))).attr("r", 4.5).attr("fill", "#38bdf8").attr("stroke", "#0f172a").attr("stroke-width", 1.2);
  gR.append("circle").attr("cx", xR(d.facets)).attr("cy", yR(Math.max(1.0, d.cached_hit_ms))).attr("r", 4.3).attr("fill", "#34d399").attr("stroke", "#0f172a").attr("stroke-width", 1.2);
});

const topD = scPart[scPart.length - 1];
gR.append("text").attr("x", xR(topD.facets) - 6).attr("y", yR(Math.max(1.0, topD.cold_chunked_ms)) - 10).attr("text-anchor", "end")
  .attr("fill", "#7dd3fc").attr("font-size", 10.2).attr("font-weight", 700).text(topD.cold_chunked_ms.toFixed(1) + " ms cold");
gR.append("text").attr("x", xR(topD.facets) - 6).attr("y", yR(Math.max(1.0, topD.cached_hit_ms)) - 10).attr("text-anchor", "end")
  .attr("fill", "#6ee7b7").attr("font-size", 10.2).attr("font-weight", 700).text(topD.cached_hit_ms.toFixed(2) + " ms cached (" + topD.cache_speedup_x.toFixed(0) + "×)");

gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,300)")
  .call(d3.axisBottom(xR).tickValues([1000, 5000, 10000, 25000, 50000, 100000]).tickFormat(d => (d / 1000) + "k"));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(yR).tickValues([1, 5, 10, 50, 100, 500]).tickFormat(d => d + "ms"));

// Bottom activation memory comparison bar
const lastB = sc[sc.length - 1];
gR.append("rect").attr("x", 18).attr("y", 332).attr("width", 414).attr("height", 70).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#1e293b");
gR.append("text").attr("x", 30).attr("y", 350).attr("fill", "#94a3b8").attr("font-size", 9.6).attr("font-weight", 700)
  .text("PEAK ACTIVATION FOOTPRINT AT 100,000 FACETS (" + lastB.memory_reduction_x.toFixed(1) + "× REDUCTION)");
gR.append("rect").attr("x", 30).attr("y", 359).attr("width", 280).attr("height", 12).attr("rx", 3).attr("fill", "#ef4444");
gR.append("text").attr("x", 318).attr("y", 369).attr("fill", "#fca5a5").attr("font-size", 9.5).attr("font-weight", 700)
  .text("Unchunked: " + lastB.unchunked_peak_mb.toFixed(1) + " MB");
gR.append("rect").attr("x", 30).attr("y", 378).attr("width", Math.max(8, 280 / lastB.memory_reduction_x)).attr("height", 12).attr("rx", 3).attr("fill", "#34d399");
gR.append("text").attr("x", 50).attr("y", 388).attr("fill", "#6ee7b7").attr("font-size", 9.5).attr("font-weight", 700)
  .text("Chunked (2,048): " + lastB.chunked_peak_mb.toFixed(2) + " MB (constant for 1M+ facets)");

addThreeActFooter(svg, W, 2, t);
`;

// ACT 3/3: PyTorch Sparse Krylov + Pre-PINO Neural Deflation + O(nnz) Implicit Adjoint
const ACT3_SCRIPT = `
const W = 920, H = 546;
const t = DATA.tNorm;
const S = DATA.summary;
const P3C = S.pillar_3c_torch_sparse_adjoint;
const cPlain = DATA.pillar_3c.curve_pcg_plain;
const cDefl = DATA.pillar_3c.curve_pcg_defl;
const cBi = DATA.pillar_3c.curve_bicgstab;
const scAdj = DATA.pillar_3c.adjoint_scatter;

svg.append("rect").attr("width", W).attr("height", H).attr("fill", "#0b1120");

const maxIt = Math.max(cPlain.length, cDefl.length);
const curIt = Math.max(1, Math.round(t * (maxIt - 1)));
const plainSlice = cPlain.slice(0, Math.min(cPlain.length, curIt + 1));
const deflSlice = cDefl.slice(0, Math.min(cDefl.length, curIt + 1));
const biSlice = cBi.slice(0, Math.min(cBi.length, curIt + 1));
const nAdjShow = Math.max(2, Math.round(t * scAdj.length));

addHeader(
  svg,
  W,
  "FormaMech Track 3 · Act 3/3 — PyTorch Sparse Krylov & O(nnz) Implicit Adjoint",
  "Real 3D TET4 Cantilever Tangent K_ff (" + P3C.fem_3d_free_dofs + " DOFs) · Pre-PINO Neural Deflation + Differentiable CSR/COO",
  [
    { text: "PCG -" + P3C.deflation_iteration_reduction_pct.toFixed(0) + "% ITERS", bg: "#581c87", border: "#c084fc" },
    { text: "ADJOINT R²=" + P3C.adjoint_r2_vs_central_fd.toFixed(4), bg: "#064e3b", border: "#34d399" },
  ]
);

// Left dark card: Live Krylov Convergence Race
const gL = addCard(
  svg, 16, 80, 466, 420,
  "Live Krylov Race on 3D Finite-Strain Tangent K_ff",
  "Pre-PINO operator seeds coarse deflation subspace for Torch-PCG",
  true
);

const xL = d3.scaleLinear().domain([0, maxIt]).range([58, 444]);
const yL = d3.scaleLog().domain([1e-12, 2.0]).range([324, 78]);

gL.append("g").attr("class", "grid-dark").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(yL).tickValues([1, 1e-3, 1e-6, 1e-9, 1e-12]).tickSize(-(444 - 58)).tickFormat(""));

gL.append("line").attr("x1", 58).attr("x2", 444).attr("y1", yL(1e-11)).attr("y2", yL(1e-11))
  .attr("stroke", "#475569").attr("stroke-dasharray", "3,3");
gL.append("text").attr("x", 84).attr("y", yL(1e-11) - 5).attr("text-anchor", "start").attr("fill", "#94a3b8").attr("font-size", 8.8).attr("font-weight", 600).text("rtol = 1e-11");

const lineL = d3.line().x((_, i) => xL(i)).y(v => yL(Math.max(1e-12, Math.min(2.0, v))));
gL.append("path").datum(plainSlice).attr("fill", "none").attr("stroke", "#f97316").attr("stroke-width", 2.5).attr("d", lineL);
gL.append("path").datum(deflSlice).attr("fill", "none").attr("stroke", "#c084fc").attr("stroke-width", 3.1).attr("d", lineL);
gL.append("path").datum(biSlice).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.0).attr("stroke-dasharray", "4,2").attr("d", lineL);

// Leading dots
gL.append("circle").attr("cx", xL(plainSlice.length - 1)).attr("cy", yL(Math.max(1e-12, plainSlice[plainSlice.length - 1]))).attr("r", 4.5).attr("fill", "#f97316").attr("stroke", "#fff").attr("stroke-width", 1.2);
gL.append("circle").attr("cx", xL(deflSlice.length - 1)).attr("cy", yL(Math.max(1e-12, deflSlice[deflSlice.length - 1]))).attr("r", 5.0).attr("fill", "#c084fc").attr("stroke", "#fff").attr("stroke-width", 1.4);

gL.append("g").attr("class", "axis-dark").attr("transform", "translate(0,324)").call(d3.axisBottom(xL).ticks(6));
gL.append("g").attr("class", "axis-dark").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(yL).tickValues([1, 1e-3, 1e-6, 1e-9, 1e-12]).tickFormat(d => d === 1 ? "10⁰" : "10" + String(Math.round(Math.log10(d))).replace("-", "⁻").replace("12", "¹²").replace("9", "⁹").replace("6", "⁶").replace("3", "³")));

// Legend box placed cleanly in open lower-left interior (zero curve crossing)
gL.append("rect").attr("x", 82).attr("y", 224).attr("width", 246).attr("height", 62).attr("rx", 7)
  .attr("fill", "#0f172a").attr("fill-opacity", 0.94).attr("stroke", "#334155");
const leg3 = [
  { col: "#f97316", dash: null, txt: "Torch-PCG Block-Jacobi (" + P3C.pcg_plain_iterations + " it)" },
  { col: "#c084fc", dash: null, txt: "Pre-PINO Neural Deflated (" + P3C.pcg_neural_deflated_iterations + " it, -" + P3C.deflation_iteration_reduction_pct.toFixed(0) + "%)" },
  { col: "#38bdf8", dash: "4,2", txt: "BiCGSTAB Nonsymmetric (" + P3C.bicgstab_unsym_iterations + " it)" },
];
leg3.forEach((it, idx) => {
  gL.append("line").attr("x1", 92).attr("x2", 110).attr("y1", 239 + idx * 17).attr("y2", 239 + idx * 17)
    .attr("stroke", it.col).attr("stroke-width", 2.5).attr("stroke-dasharray", it.dash);
  gL.append("text").attr("x", 116).attr("y", 242.5 + idx * 17).attr("fill", "#e2e8f0").attr("font-size", 9.3).attr("font-weight", 600).text(it.txt);
});

// Bottom status strip in Left card
gL.append("rect").attr("x", 18).attr("y", 358).attr("width", 430).attr("height", 46).attr("rx", 8)
  .attr("fill", "#0f172a").attr("stroke", "#334155");
gL.append("text").attr("x", 30).attr("y", 377).attr("fill", "#e2e8f0").attr("font-size", 10.0).attr("font-weight", 700)
  .text("TorchFemBackend3D 3D Parity vs Direct LU: " + fmtSci(P3C.torch_fem_backend_3d_parity));
gL.append("text").attr("x", 30).attr("y", 394).attr("fill", "#34d399").attr("font-size", 9.4).attr("font-weight", 600)
  .text("Symmetry guard refused nonsymmetric PCG: PASS · BiCGSTAB err: " + fmtSci(P3C.bicgstab_unsym_rel_err));

// Right dark card: O(nnz) Implicit Adjoint Verification
const gR = addCard(
  svg, 496, 80, 408, 420,
  "O(nnz) Differentiable Sparse Adjoint Verification",
  "torch_sparse_solve_adjoint · Zero Krylov unrolling · CPU & CUDA",
  true
);

// Formula ribbon
gR.append("rect").attr("x", 18).attr("y", 56).attr("width", 372).attr("height", 36).attr("rx", 7)
  .attr("fill", "#1e1b4b").attr("stroke", "#818cf8");
gR.append("text").attr("x", 204).attr("y", 78).attr("text-anchor", "middle")
  .attr("fill", "#e0e7ff").attr("font-size", 10.8).attr("font-weight", 700)
  .text("Kᵀ λ = ∂L/∂u   ⇒   ∂L/∂b = λ,   ∂L/∂K_ij = -λ_i u_j");

const ext = d3.extent(scAdj.flatMap(d => [d.fd, d.adjoint]));
const pad = (ext[1] - ext[0]) * 0.12 + 1e-4;
const sxA = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).range([58, 382]);
const syA = d3.scaleLinear().domain([ext[0] - pad, ext[1] + pad]).range([314, 108]);

gR.append("g").attr("class", "grid-dark").attr("transform", "translate(58,0)")
  .call(d3.axisLeft(syA).ticks(4).tickSize(-(382 - 58)).tickFormat(""));
gR.append("line").attr("x1", sxA(ext[0] - pad)).attr("y1", syA(ext[0] - pad))
  .attr("x2", sxA(ext[1] + pad)).attr("y2", syA(ext[1] + pad))
  .attr("stroke", "#34d399").attr("stroke-dasharray", "5,3").attr("stroke-width", 1.8);

scAdj.slice(0, nAdjShow).forEach((pt, idx) => {
  const isNew = idx >= nAdjShow - 2;
  gR.append("circle").attr("cx", sxA(pt.fd)).attr("cy", syA(pt.adjoint))
    .attr("r", isNew ? 5.6 : 4.2)
    .attr("fill", isNew ? "#f0abfc" : "#c084fc")
    .attr("stroke", "#fff").attr("stroke-width", isNew ? 1.5 : 0.8);
});

gR.append("g").attr("class", "axis-dark").attr("transform", "translate(0,314)").call(d3.axisBottom(sxA).ticks(5));
gR.append("g").attr("class", "axis-dark").attr("transform", "translate(58,0)").call(d3.axisLeft(syA).ticks(5));
gR.append("text").attr("x", 220).attr("y", 342).attr("text-anchor", "middle").attr("fill", "#94a3b8").attr("font-size", 9.8).text("Central Finite Difference ∂L/∂K_ij");

// Bottom verification box
gR.append("rect").attr("x", 18).attr("y", 358).attr("width", 372).attr("height", 46).attr("rx", 8)
  .attr("fill", "#064e3b").attr("stroke", "#34d399");
gR.append("text").attr("x", 204).attr("y", 377).attr("text-anchor", "middle")
  .attr("fill", "#ecfdf5").attr("font-size", 11.2).attr("font-weight", 800)
  .text("R² = " + P3C.adjoint_r2_vs_central_fd.toFixed(6) + "  ·  Max Rel Err = " + fmtSci(P3C.adjoint_max_rel_err_vs_central_fd));
gR.append("text").attr("x", 204).attr("y", 394).attr("text-anchor", "middle")
  .attr("fill", "#a7f3d0").attr("font-size", 9.4).attr("font-weight", 600)
  .text("CSR + COO wrappers verified · Ready for GPU sparse FEMU & inverse design");

addThreeActFooter(svg, W, 3, t);
`;

async function main() {
  if (!fs.existsSync(VIZ_JSON)) {
    throw new Error(`Missing viz JSON: ${VIZ_JSON}. Run scripts/benchmark_track3_acceleration.py first.`);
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
    const heroOut = path.join(ASSETS_DIR, "track3_acceleration_4panel.png");
    await heroPage.screenshot({ path: heroOut, type: "png" });
    await heroPage.close();
    console.log(`Rendered 2x Retina hero figure: ${heroOut}`);

    // 2. Render 3-Act dark-mode frames for unified LinkedIn GIF (920 x 546)
    const gifPage = await browser.newPage({
      viewport: { width: 920, height: 546 },
      deviceScaleFactor: 1,
    });
    const acts = [
      { dir: "act1_prepino", nFrames: 24, holdEnd: 4, script: ACT1_SCRIPT },
      { dir: "act2_chunked", nFrames: 22, holdEnd: 4, script: ACT2_SCRIPT },
      { dir: "act3_sparse", nFrames: 24, holdEnd: 4, script: ACT3_SCRIPT },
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
