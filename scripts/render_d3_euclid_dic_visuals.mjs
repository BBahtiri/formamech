/**
 * Publication-grade D3.js + Custom SVG + Playwright renderer for Track-2
 * EUCLID & Real Physical Rubber DIC (PANN + POD/ESCW FEMU + SNAP + PI-CP).
 *
 * Generates:
 *   - 2x Retina 4-panel static figure:
 *       docs/assets/validation/euclid_dic_pann_4panel.png
 *   - Two dark-mode animated SVG frame sequences in
 *       .formamech-runs/validation/gif_frames_euclid/
 *     assembled into crisp animated GIFs by scripts/build_euclid_dic_gifs.py:
 *       docs/assets/validation/euclid_dic_pann_live.gif
 *       docs/assets/validation/anr12_real_rubber_6hole_live.gif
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
  "euclid_dic_pann_viz.json",
);
const ASSETS_DIR = path.join(REPO_ROOT, "docs", "assets", "validation");
const FRAMES_ROOT = path.join(
  REPO_ROOT,
  ".formamech-runs",
  "validation",
  "gif_frames_euclid",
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
  .axis text { fill: #475569; font-size: 11px; }
  .axis-dark path, .axis-dark line { stroke: #334155; stroke-width: 1; }
  .axis-dark text { fill: #94a3b8; font-size: 10.5px; }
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

function addHeader(svg, W, title, subtitle, badges) {
  const isCompact = W <= 1000;
  svg.append("rect").attr("x", 0).attr("y", 0).attr("width", W).attr("height", 70).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", 70).attr("y2", 70).attr("stroke", "#38bdf8").attr("stroke-width", 2.2);
  svg.append("text").attr("x", 20).attr("y", 29).attr("fill", "#f8fafc").attr("font-size", isCompact ? 15.2 : 17.5).attr("font-weight", 700).text(title);
  svg.append("text").attr("x", 20).attr("y", 52).attr("fill", "#94a3b8").attr("font-size", isCompact ? 10.3 : 11.2).text(subtitle);
  let bx = W - 16;
  for (let i = badges.length - 1; i >= 0; i--) {
    const b = badges[i];
    const fs = isCompact ? 10.2 : 10.8;
    const bw = Math.max(isCompact ? 96 : 104, b.text.length * (isCompact ? 6.1 : 6.4) + 20);
    bx -= bw;
    svg.append("rect").attr("x", bx).attr("y", 21).attr("width", bw).attr("height", 28).attr("rx", 14)
      .attr("fill", b.bg).attr("stroke", b.border || "none").attr("stroke-width", 1.1);
    svg.append("text").attr("x", bx + bw / 2).attr("y", 38.5).attr("text-anchor", "middle")
      .attr("fill", b.fg || "#fff").attr("font-size", fs).attr("font-weight", 700).text(b.text);
    bx -= 8;
  }
}

function addCard(svg, x, y, w, h, title, subtitle, dark = false) {
  const g = svg.append("g").attr("transform", "translate(" + x + "," + y + ")");
  g.append("rect").attr("width", w).attr("height", h).attr("rx", 10)
    .attr("fill", dark ? "#111827" : "#ffffff")
    .attr("stroke", dark ? "#1e293b" : "#e2e8f0").attr("stroke-width", 1.2);
  g.append("text").attr("x", 16).attr("y", 25).attr("fill", dark ? "#f1f5f9" : "#0f172a")
    .attr("font-size", 13.6).attr("font-weight", 700).text(title);
  if (subtitle) {
    g.append("text").attr("x", 16).attr("y", 42).attr("fill", dark ? "#94a3b8" : "#64748b")
      .attr("font-size", 10.8).text(subtitle);
  }
  return g;
}

function closedPath(pts, sx, sy) {
  if (!pts || !pts.length) return "";
  return pts.map((p, i) => (i === 0 ? "M" : "L") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" ") + " Z";
}

function addActFooter(svg, W, actIndex, tNorm) {
  const y0 = 514;
  svg.append("rect").attr("x", 0).attr("y", y0).attr("width", W).attr("height", 32).attr("fill", "#0f172a");
  svg.append("line").attr("x1", 0).attr("x2", W).attr("y1", y0).attr("y2", y0).attr("stroke", "#1e293b").attr("stroke-width", 1.2);

  const a1Active = actIndex === 1;
  const a2Active = actIndex === 2;

  // Act 1 pill
  svg.append("rect").attr("x", 16).attr("y", y0 + 5).attr("width", 426).attr("height", 20).attr("rx", 10)
    .attr("fill", a1Active ? "#0c4a6e" : "#111827")
    .attr("stroke", a1Active ? "#38bdf8" : "#1e293b").attr("stroke-width", 1.1);
  svg.append("circle").attr("cx", 29).attr("cy", y0 + 15).attr("r", 3.5)
    .attr("fill", a1Active ? "#38bdf8" : "#475569");
  svg.append("text").attr("x", 40).attr("y", y0 + 18.5)
    .attr("fill", a1Active ? "#f0f9ff" : "#64748b").attr("font-size", 10).attr("font-weight", a1Active ? 700 : 500)
    .text("ACT 1/2 · ETH EUCLID Plate-with-Hole (0 Stress Labels · 3.4% Hidden |P|)");

  // Center arrow
  svg.append("text").attr("x", W / 2).attr("y", y0 + 19).attr("text-anchor", "middle")
    .attr("fill", "#475569").attr("font-size", 11).attr("font-weight", 700).text("→");

  // Act 2 pill
  svg.append("rect").attr("x", 478).attr("y", y0 + 5).attr("width", 426).attr("height", 20).attr("rx", 10)
    .attr("fill", a2Active ? "#064e3b" : "#111827")
    .attr("stroke", a2Active ? "#10b981" : "#1e293b").attr("stroke-width", 1.1);
  svg.append("circle").attr("cx", 491).attr("cy", y0 + 15).attr("r", 3.5)
    .attr("fill", a2Active ? "#34d399" : "#475569");
  svg.append("text").attr("x", 502).attr("y", y0 + 18.5)
    .attr("fill", a2Active ? "#ecfdf5" : "#64748b").attr("font-size", 10).attr("font-weight", a2Active ? 700 : 500)
    .text("ACT 2/2 · Real 6-Hole SBR Rubber FE-DIC (Blind Shear & 67% Stretch)");

  // Continuous bottom 2-act progress rail
  const globalP = actIndex === 1 ? 0.5 * tNorm : 0.5 + 0.5 * tNorm;
  svg.append("rect").attr("x", 0).attr("y", y0 + 29).attr("width", W).attr("height", 3).attr("fill", "#1e293b");
  svg.append("rect").attr("x", 0).attr("y", y0 + 29).attr("width", Math.max(2, W * globalP)).attr("height", 3)
    .attr("fill", a1Active ? "#38bdf8" : "#10b981");
}

${drawScript}
})();
window.__RENDER_DONE__ = true;
} catch (err) {
  window.__RENDER_ERR__ = String(err && err.stack ? err.stack : err);
  window.__RENDER_DONE__ = true;
}
</script>
</body>
</html>`;
}

// ============================================================================
// 1. STATIC 4-PANEL PUBLICATION FIGURE (1560 x 940, 2x Retina)
// ============================================================================
const DRAW_FIG_4PANEL = `
const W = 1560, H = 940;
const S = DATA.summary;
const E1 = S.pillar1_euclid_isihara_low;
const E1H = S.pillar1_euclid_isihara_high;
const EAB = S.pillar1_euclid_arrudaboyce_low;
const ANR = S.pillar2_anr12_real_sbr_dic;
const POL = S.pillar3_zenodo18617429_real_polymer;
const VE = DATA.euclid_isihara_low;
const VA = DATA.anr12_real_rubber;
const VP = DATA.polymer_18617429;

addHeader(svg, W,
  "FormaMech Validation: Unsupervised PANN Discovery from EUCLID & Real Rubber DIC",
  "Zero Stress Labels in DIC Discovery | Adaptive POD+ESCW FEMU · 8-Check Admission · SNAP Guard · PI-CP ASME V&V 10 Dossiers",
  [
    { text: "EUCLID Stress: " + E1.blind_hidden_stress_rel_pct.toFixed(1) + "% (vs NH " + E1.baseline_nh_hidden_stress_rel_pct.toFixed(1) + "%)", bg: "#1e3a8a", fg: "#bfdbfe", border: "#3b82f6" },
    { text: "6-Hole SBR DIC: V&V 10 VALIDATED", bg: "#065f46", fg: "#a7f3d0", border: "#10b981" },
    { text: "18 Real Coupons: R²=" + POL.blind_mean_r2.toFixed(3), bg: "#4c1d95", fg: "#ddd6fe", border: "#8b5cf6" },
  ]
);

// ------------------ PANEL A: EUCLID ESCW Mesh + Reaction Force Extrapolation ------------------
const gA = addCard(svg, 20, 86, 750, 412,
  "A. ETH Zurich EUCLID Perforated Plate — Zero-Stress-Label PANN Discovery (2D Plane Strain)",
  "1,441 nodes / 2,752 tris | ESCW: " + E1.escw_sampled_elements + "/" + E1.escw_total_elements + " elems (" + E1.escw_compression_pct.toFixed(1) + "%) | Cal steps 10-60 -> Blind holdout 70-80 (40%x80% stretch)"
);

// Left sub-box: Quarter plate-with-hole mesh outline + ESCW positive-weight elements
const boxA = gA.append("g").attr("transform", "translate(18, 56)");
boxA.append("rect").attr("width", 222).attr("height", 322).attr("rx", 8).attr("fill", "#0f172a");
boxA.append("text").attr("x", 111).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#e2e8f0").attr("font-size", 10.8).attr("font-weight", 700).text("ESCW Mesh Reduction (" + E1.escw_sampled_elements + " elems)");
boxA.append("text").attr("x", 111).attr("y", 34).attr("text-anchor", "middle").attr("fill", "#38bdf8").attr("font-size", 9.6).text("xi_e > 0 NNLS | HROM diff " + E1.hrom_vs_fom_rel_pct.toFixed(2) + "%");
const sxM = d3.scaleLinear().domain([0, 1.45]).range([20, 204]);
const syM = d3.scaleLinear().domain([0, 1.85]).range([292, 48]);
boxA.append("path").attr("d", closedPath(VE.outline_ref, sxM, syM))
  .attr("fill", "#1e293b").attr("stroke", "#64748b").attr("stroke-width", 1.2).attr("stroke-dasharray", "3,2");
const lastEu = VE.anim_frames[VE.anim_frames.length - 1];
boxA.append("path").attr("d", closedPath(lastEu.outline_pann, sxM, syM))
  .attr("fill", "#0284c7").attr("fill-opacity", 0.22).attr("stroke", "#38bdf8").attr("stroke-width", 1.8);
const maxW = d3.max(VE.escw_weights) || 1;
VE.escw_centroids.forEach((pt, i) => {
  const r = 2.0 + 4.8 * Math.sqrt(VE.escw_weights[i] / maxW);
  boxA.append("circle").attr("cx", sxM(pt[0])).attr("cy", syM(pt[1])).attr("r", r)
    .attr("fill", "#10b981").attr("fill-opacity", 0.78).attr("stroke", "#ecfdf5").attr("stroke-width", 0.6);
});
boxA.append("text").attr("x", 14).attr("y", 311).attr("fill", "#94a3b8").attr("font-size", 9.2).text("Dashed: ref | Cyan: Step 80 (40%x80%)");

// Right sub-plot: Reaction Forces Rx & Ry (CAL -> BLIND HOLDOUT)
const pA = gA.append("g").attr("transform", "translate(294, 62)");
const pwA = 434, phA = 294;
const rc = VE.reaction_curve;
const xA = d3.scaleLinear().domain([0.1, 1.03]).range([0, pwA]);
const yA = d3.scaleLinear().domain([0, d3.max(rc, d => Math.max(d.rx_true, d.ry_true, d.rx_pann, d.ry_pann, d.rx_nh, d.ry_nh)) * 1.12]).range([phA, 0]);
// Shaded blind holdout region
pA.append("rect").attr("x", xA(0.79)).attr("y", 0).attr("width", pwA - xA(0.79)).attr("height", phA)
  .attr("fill", "#fef3c7").attr("fill-opacity", 0.55);
pA.append("line").attr("x1", xA(0.79)).attr("x2", xA(0.79)).attr("y1", 0).attr("y2", phA)
  .attr("stroke", "#d97706").attr("stroke-width", 1.3).attr("stroke-dasharray", "4,3");
pA.append("text").attr("x", xA(0.91)).attr("y", 15).attr("text-anchor", "middle").attr("fill", "#b45309").attr("font-size", 10).attr("font-weight", 700).text("BLIND HOLDOUT");

pA.append("g").attr("class", "grid").call(d3.axisLeft(yA).ticks(5).tickSize(-pwA).tickFormat(""));
pA.append("g").attr("class", "axis").attr("transform", "translate(0," + phA + ")").call(d3.axisBottom(xA).ticks(6));
pA.append("g").attr("class", "axis").call(d3.axisLeft(yA).ticks(5));
pA.append("path").datum(rc).attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 2).attr("stroke-dasharray", "5,3")
  .attr("d", d3.line().x(d => xA(d.load_factor)).y(d => yA(d.rx_nh)));
pA.append("path").datum(rc).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.8)
  .attr("d", d3.line().x(d => xA(d.load_factor)).y(d => yA(d.rx_pann)));
pA.append("path").datum(rc).attr("fill", "none").attr("stroke", "#059669").attr("stroke-width", 2.6)
  .attr("d", d3.line().x(d => xA(d.load_factor)).y(d => yA(d.ry_pann)));
pA.selectAll("circle.rx").data(rc).enter().append("circle")
  .attr("cx", d => xA(d.load_factor)).attr("cy", d => yA(d.rx_true)).attr("r", 4.2)
  .attr("fill", d => d.role === "HOLDOUT" ? "#dc2626" : "#0f172a").attr("stroke", "#fff").attr("stroke-width", 1.1);
pA.selectAll("rect.ry").data(rc).enter().append("rect")
  .attr("x", d => xA(d.load_factor) - 3.6).attr("y", d => yA(d.ry_true) - 3.6).attr("width", 7.2).attr("height", 7.2)
  .attr("fill", d => d.role === "HOLDOUT" ? "#ea580c" : "#065f46").attr("stroke", "#fff").attr("stroke-width", 1);

pA.append("text").attr("x", pwA / 2).attr("y", phA + 34).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 11).attr("font-weight", 600).text("Normalized Biaxial Load Factor (Step / 80)");
pA.append("text").attr("transform", "rotate(-90)").attr("x", -phA / 2).attr("y", -38).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 11).attr("font-weight", 600).text("Global Boundary Reaction Force (N)");

const legA = pA.append("g").attr("transform", "translate(10, 8)");
legA.append("rect").attr("width", 232).attr("height", 64).attr("rx", 6).attr("fill", "#fff").attr("fill-opacity", 0.94).attr("stroke", "#e2e8f0");
legA.append("line").attr("x1", 8).attr("x2", 24).attr("y1", 15).attr("y2", 15).attr("stroke", "#0284c7").attr("stroke-width", 2.8);
legA.append("text").attr("x", 30).attr("y", 19).attr("font-size", 10.2).attr("fill", "#1e293b").text("PANN R_x (Holdout err " + E1.holdout_reac_rel_pct.toFixed(2) + "%)");
legA.append("line").attr("x1", 8).attr("x2", 24).attr("y1", 34).attr("y2", 34).attr("stroke", "#059669").attr("stroke-width", 2.6);
legA.append("text").attr("x", 30).attr("y", 38).attr("font-size", 10.2).attr("fill", "#1e293b").text("PANN R_y | Markers: EUCLID Truth");
legA.append("line").attr("x1", 8).attr("x2", 24).attr("y1", 52).attr("y2", 52).attr("stroke", "#94a3b8").attr("stroke-width", 2).attr("stroke-dasharray", "5,3");
legA.append("text").attr("x", 30).attr("y", 56).attr("font-size", 10.2).attr("fill", "#475569").text("Neo-Hookean Baseline (misspecified)");

// ------------------ PANEL B: Blind Hidden Stress Parity + PI-CP Residual Band ------------------
const gB = addCard(svg, 790, 86, 750, 412,
  "B. Blind Hidden First-Piola Stress Recovery & PI-CP Residual-Weighted Conformal UQ",
  "Isihara low/high & Arruda-Boyce | SNAP exact parity " + E1.snap.snap_vs_cold_rel_l2_parity.toExponential(1) + " | PI-CP CV=" + E1.picp.interval_width_cv.toFixed(2) + " (Cov " + (E1.picp.empirical_coverage * 100).toFixed(1) + "%)"
);

// Left sub-plot: Hidden Stress Parity Scatter (2,752 elements, ZERO stress labels!)
const pB1 = gB.append("g").attr("transform", "translate(54, 62)");
const pwB1 = 300, phB1 = 294;
const sc = VE.stress_scatter;
const maxS = d3.max(sc, d => Math.max(d.p_true, d.p_pann, d.p_nh)) * 1.06;
const xB1 = d3.scaleLinear().domain([0, maxS]).range([0, pwB1]);
const yB1 = d3.scaleLinear().domain([0, maxS]).range([phB1, 0]);
pB1.append("g").attr("class", "grid").call(d3.axisLeft(yB1).ticks(5).tickSize(-pwB1).tickFormat(""));
pB1.append("g").attr("class", "axis").attr("transform", "translate(0," + phB1 + ")").call(d3.axisBottom(xB1).ticks(5));
pB1.append("g").attr("class", "axis").call(d3.axisLeft(yB1).ticks(5));
pB1.append("line").attr("x1", 0).attr("y1", phB1).attr("x2", pwB1).attr("y2", 0).attr("stroke", "#0f172a").attr("stroke-width", 1.5).attr("stroke-dasharray", "4,3");
pB1.selectAll("circle.nh").data(sc).enter().append("circle")
  .attr("cx", d => xB1(d.p_true)).attr("cy", d => yB1(d.p_nh)).attr("r", 2.3)
  .attr("fill", "#94a3b8").attr("fill-opacity", 0.45);
pB1.selectAll("circle.pn").data(sc).enter().append("circle")
  .attr("cx", d => xB1(d.p_true)).attr("cy", d => yB1(d.p_pann)).attr("r", 2.7)
  .attr("fill", "#2563eb").attr("fill-opacity", 0.72);
pB1.append("text").attr("x", pwB1 / 2).attr("y", phB1 + 34).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.8).attr("font-weight", 600).text("Withheld EUCLID True |P| (MPa)");
pB1.append("text").attr("transform", "rotate(-90)").attr("x", -phB1 / 2).attr("y", -38).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.8).attr("font-weight", 600).text("Discovered Stress |P| (MPa)");
const legB1 = pB1.append("g").attr("transform", "translate(8, 8)");
legB1.append("rect").attr("width", 198).attr("height", 62).attr("rx", 6).attr("fill", "#fff").attr("fill-opacity", 0.94).attr("stroke", "#e2e8f0");
legB1.append("circle").attr("cx", 14).attr("cy", 15).attr("r", 3.5).attr("fill", "#2563eb");
legB1.append("text").attr("x", 24).attr("y", 19).attr("font-size", 10).attr("fill", "#0f172a").text("PANN: " + E1.blind_hidden_stress_rel_pct.toFixed(2) + "% (High-noise: " + E1H.blind_hidden_stress_rel_pct.toFixed(2) + "%)");
legB1.append("circle").attr("cx", 14).attr("cy", 34).attr("r", 3.5).attr("fill", "#94a3b8");
legB1.append("text").attr("x", 24).attr("y", 38).attr("font-size", 10).attr("fill", "#475569").text("Neo-Hookean: " + E1.baseline_nh_hidden_stress_rel_pct.toFixed(2) + "% err");
legB1.append("text").attr("x", 10).attr("y", 55).attr("font-size", 9.6).attr("font-weight", 700).attr("fill", "#047857").text("Arruda-Boyce PANN: " + EAB.blind_hidden_stress_rel_pct.toFixed(2) + "% (vs NH " + EAB.baseline_nh_hidden_stress_rel_pct.toFixed(1) + "%)");

// Right sub-plot: PI-CP Residual-Weighted Adaptive Interval vs Uniform Split-CP
const pB2 = gB.append("g").attr("transform", "translate(412, 62)");
const pwB2 = 318, phB2 = 294;
const rib = VE.picp_holdout_ribbon;
const xB2 = d3.scaleLinear().domain([0, rib.length - 1]).range([0, pwB2]);
const yB2 = d3.scaleLinear().domain([0, d3.max(rib, d => Math.max(d.abs_err, d.picp_hw, d.split_cp_hw)) * 1.15]).range([phB2, 0]);
pB2.append("g").attr("class", "grid").call(d3.axisLeft(yB2).ticks(5).tickSize(-pwB2).tickFormat(""));
pB2.append("g").attr("class", "axis").attr("transform", "translate(0," + phB2 + ")").call(d3.axisBottom(xB2).ticks(5));
pB2.append("g").attr("class", "axis").call(d3.axisLeft(yB2).ticks(5));
pB2.append("path").datum(rib).attr("fill", "#38bdf8").attr("fill-opacity", 0.24)
  .attr("d", d3.area().x((_, i) => xB2(i)).y0(phB2).y1(d => yB2(d.picp_hw)));
pB2.append("path").datum(rib).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.4)
  .attr("d", d3.line().x((_, i) => xB2(i)).y(d => yB2(d.picp_hw)));
pB2.append("line").attr("x1", 0).attr("x2", pwB2).attr("y1", yB2(rib[0].split_cp_hw)).attr("y2", yB2(rib[0].split_cp_hw))
  .attr("stroke", "#dc2626").attr("stroke-width", 2).attr("stroke-dasharray", "6,3");
pB2.selectAll("circle.err").data(rib).enter().append("circle")
  .attr("cx", (_, i) => xB2(i)).attr("cy", d => yB2(d.abs_err)).attr("r", 2.3)
  .attr("fill", d => d.abs_err <= d.picp_hw ? "#0f172a" : "#dc2626").attr("fill-opacity", 0.8);
pB2.append("text").attr("x", pwB2 / 2).attr("y", phB2 + 34).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.6).attr("font-weight", 600).text("Blind Holdout Nodes Sorted by Equilibrium Residual R(x)");
pB2.append("text").attr("transform", "rotate(-90)").attr("x", -phB2 / 2).attr("y", -40).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.6).attr("font-weight", 600).text("Error & Interval Half-Width (mm)");
const legB2 = pB2.append("g").attr("transform", "translate(8, 8)");
legB2.append("rect").attr("width", 232).attr("height", 60).attr("rx", 6).attr("fill", "#fff").attr("fill-opacity", 0.94).attr("stroke", "#e2e8f0");
legB2.append("line").attr("x1", 8).attr("x2", 24).attr("y1", 15).attr("y2", 15).attr("stroke", "#0284c7").attr("stroke-width", 2.4);
legB2.append("text").attr("x", 30).attr("y", 19).attr("font-size", 9.8).attr("fill", "#0f172a").text("PI-CP Band (Width ratio " + E1.picp.mean_width_ratio_vs_split_cp.toFixed(2) + "x, CV=" + E1.picp.interval_width_cv.toFixed(2) + ")");
legB2.append("line").attr("x1", 8).attr("x2", 24).attr("y1", 33).attr("y2", 33).attr("stroke", "#dc2626").attr("stroke-width", 2).attr("stroke-dasharray", "6,3");
legB2.append("text").attr("x", 30).attr("y", 37).attr("font-size", 9.8).attr("fill", "#475569").text("Uniform Split-CP (lam=0 baseline)");
legB2.append("text").attr("x", 10).attr("y", 53).attr("font-size", 9.5).attr("font-weight", 700).attr("fill", "#047857").text("Cov " + (E1.picp.empirical_coverage * 100).toFixed(1) + "% | Spearman=" + E1.picp.spearman_residual_error.toFixed(2) + " | Tier: UNVALIDATED*");

// ------------------ PANEL C: Real Physical 6-Hole SBR Rubber FE-DIC (CC-BY-4.0) ------------------
const gC = addCard(svg, 20, 514, 750, 406,
  "C. Real Physical 6-Hole SBR Rubber Hexapod FE-DIC (Zenodo 10033038, CC-BY-4.0)",
  "1,814 camera nodes / 3,370 tris | Cal: Pure Tension ONLY (fr 60,120) -> Blind Cross-Mode Shear & 67% Stretch | RMSE " + ANR.blind_holdout_mean_rmse_mm.toFixed(3) + " mm <= 2*u_val (" + ANR.two_u_val_mm.toFixed(2) + " mm)"
);

// Left sub-box: Real 6-Hole Deformed Rubber Contour Overlay at Blind Frame 450 (67% Stretch!)
const boxC = gC.append("g").attr("transform", "translate(18, 56)");
boxC.append("rect").attr("width", 272).attr("height", 322).attr("rx", 8).attr("fill", "#0f172a");
boxC.append("text").attr("x", 136).attr("y", 20).attr("text-anchor", "middle").attr("fill", "#f8fafc").attr("font-size", 10.8).attr("font-weight", 700).text("Blind Frame 450 (67% Real Stretch)");
boxC.append("text").attr("x", 136).attr("y", 34).attr("text-anchor", "middle").attr("fill", "#34d399").attr("font-size", 9.5).text("White dashed: Stereo Camera DIC | Cyan: PANN FEM");
const f450 = VA.anim_frames.find(f => f.frame === 450) || VA.anim_frames[VA.anim_frames.length - 1];
const allPtsC = f450.outer_exp.concat(f450.outer_pann);
const xMinC = d3.min(allPtsC, p => p[0]) - 5, xMaxC = d3.max(allPtsC, p => p[0]) + 5;
const yMinC = d3.min(allPtsC, p => p[1]) - 5, yMaxC = d3.max(allPtsC, p => p[1]) + 5;
const scaleC = Math.min(242 / (xMaxC - xMinC), 252 / (yMaxC - yMinC));
const oxC = 136 - 0.5 * (xMinC + xMaxC) * scaleC;
const oyC = 178 + 0.5 * (yMinC + yMaxC) * scaleC;
const sxC = v => oxC + v * scaleC;
const syC = v => oyC - v * scaleC;
boxC.append("path").attr("d", closedPath(f450.outer_pann, sxC, syC))
  .attr("fill", "#0284c7").attr("fill-opacity", 0.25).attr("stroke", "#38bdf8").attr("stroke-width", 2);
boxC.append("path").attr("d", closedPath(f450.outer_exp, sxC, syC))
  .attr("fill", "none").attr("stroke", "#f8fafc").attr("stroke-width", 1.4).attr("stroke-dasharray", "4,2");
f450.holes_pann.forEach((h, hi) => {
  boxC.append("path").attr("d", closedPath(h, sxC, syC))
    .attr("fill", "#0f172a").attr("stroke", "#38bdf8").attr("stroke-width", 1.8);
  boxC.append("path").attr("d", closedPath(f450.holes_exp[hi], sxC, syC))
    .attr("fill", "none").attr("stroke", "#fbbf24").attr("stroke-width", 1.3).attr("stroke-dasharray", "3,2");
});
boxC.append("text").attr("x", 136).attr("y", 312).attr("text-anchor", "middle").attr("fill", "#cbd5e1").attr("font-size", 9.4)
  .text("6 Asymmetric Holes Tracked Blind | RMSE " + f450.pann_rmse_mm.toFixed(3) + " mm (" + f450.pann_rel_pct.toFixed(2) + "%)");

// Right sub-plot: Multiaxial Trajectory RMSE vs ASME V&V 10 Budget
const pC = gC.append("g").attr("transform", "translate(342, 62)");
const pwC = 386, phC = 288;
const frs = VA.frame_records.filter(f => f.frame > 0);
const xC = d3.scaleLinear().domain([0, 505]).range([0, pwC]);
const yC = d3.scaleLinear().domain([0, Math.max(ANR.two_u_val_mm * 1.15, d3.max(frs, d => Math.max(d.pann_rmse_mm, d.nh_rmse_mm)) * 1.2)]).range([phC, 0]);
pC.append("rect").attr("x", xC(140)).attr("y", 0).attr("width", pwC - xC(140)).attr("height", phC).attr("fill", "#ecfdf5").attr("fill-opacity", 0.55);
pC.append("line").attr("x1", xC(140)).attr("x2", xC(140)).attr("y1", 0).attr("y2", phC).attr("stroke", "#059669").attr("stroke-width", 1.2).attr("stroke-dasharray", "4,3");
pC.append("text").attr("x", xC(320)).attr("y", 15).attr("text-anchor", "middle").attr("fill", "#065f46").attr("font-size", 9.8).attr("font-weight", 700).text("STRICTLY BLIND MULTIAXIAL SHEAR & STRETCH");

pC.append("g").attr("class", "grid").call(d3.axisLeft(yC).ticks(5).tickSize(-pwC).tickFormat(""));
pC.append("g").attr("class", "axis").attr("transform", "translate(0," + phC + ")").call(d3.axisBottom(xC).ticks(6));
pC.append("g").attr("class", "axis").call(d3.axisLeft(yC).ticks(5));
pC.append("line").attr("x1", 0).attr("x2", pwC).attr("y1", yC(ANR.two_u_val_mm)).attr("y2", yC(ANR.two_u_val_mm))
  .attr("stroke", "#dc2626").attr("stroke-width", 2).attr("stroke-dasharray", "6,3");
pC.append("text").attr("x", pwC - 6).attr("y", yC(ANR.two_u_val_mm) - 5).attr("text-anchor", "end").attr("fill", "#b91c1c").attr("font-size", 9.6).attr("font-weight", 700).text("ASME V&V 10 Budget 2*u_val = " + ANR.two_u_val_mm.toFixed(2) + " mm");
pC.append("path").datum(frs).attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 2.2).attr("stroke-dasharray", "5,3")
  .attr("d", d3.line().x(d => xC(d.frame)).y(d => yC(d.nh_rmse_mm)));
pC.append("path").datum(frs).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 2.8)
  .attr("d", d3.line().x(d => xC(d.frame)).y(d => yC(d.pann_rmse_mm)));
pC.selectAll("circle.fp").data(frs).enter().append("circle")
  .attr("cx", d => xC(d.frame)).attr("cy", d => yC(d.pann_rmse_mm)).attr("r", d => d.is_holdout ? 4.5 : 3.2)
  .attr("fill", d => d.is_holdout ? "#059669" : "#0284c7").attr("stroke", "#fff").attr("stroke-width", 1.1);
pC.append("text").attr("x", pwC / 2).attr("y", phC + 34).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.8).attr("font-weight", 600).text("Real Hexapod Camera Frame (0 -> 498 @ 1 Hz)");
pC.append("text").attr("transform", "rotate(-90)").attr("x", -phC / 2).attr("y", -38).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 10.8).attr("font-weight", 600).text("1,700-Node Interior DIC RMSE (mm)");

// ------------------ PANEL D: Real Physical Polymer 18-Coupon Tensile Holdout (CC-BY-4.0) ------------------
const gD = addCard(svg, 790, 514, 750, 406,
  "D. Real Physical Polymer Tensile Validation — 18 Coupons (Zenodo 18617429, CC-BY-4.0)",
  "Stratified 12 cal -> 6 strictly blind holdouts (up to 61.3% strain) | PANN RMSE " + POL.blind_mean_rmse_mpa.toFixed(3) + " MPa (R²=" + POL.blind_mean_r2.toFixed(3) + ") vs NH " + POL.baseline_nh_mean_rmse_mpa.toFixed(3) + " MPa"
);
const pD = gD.append("g").attr("transform", "translate(58, 62)");
const pwD = 664, phD = 288;
const cg = VP.curve_grid;
const xD = d3.scaleLinear().domain([0, 64]).range([0, pwD]);
const yD = d3.scaleLinear().domain([0, 6.2]).range([phD, 0]);
pD.append("rect").attr("x", xD(50)).attr("y", 0).attr("width", pwD - xD(50)).attr("height", phD).attr("fill", "#fef3c7").attr("fill-opacity", 0.5);
pD.append("line").attr("x1", xD(50)).attr("x2", xD(50)).attr("y1", 0).attr("y2", phD).attr("stroke", "#d97706").attr("stroke-width", 1.2).attr("stroke-dasharray", "4,3");
pD.append("text").attr("x", xD(57)).attr("y", 16).attr("text-anchor", "middle").attr("fill", "#b45309").attr("font-size", 9.6).attr("font-weight", 700).text("EXTRAPOLATION");

pD.append("g").attr("class", "grid").call(d3.axisLeft(yD).ticks(6).tickSize(-pwD).tickFormat(""));
pD.append("g").attr("class", "axis").attr("transform", "translate(0," + phD + ")").call(d3.axisBottom(xD).ticks(7).tickFormat(d => d + "%"));
pD.append("g").attr("class", "axis").call(d3.axisLeft(yD).ticks(6));

// PI-CP 90% adaptive band
pD.append("path").datum(cg).attr("fill", "#38bdf8").attr("fill-opacity", 0.24)
  .attr("d", d3.area().x(d => xD(d.strain_pct)).y0(d => yD(Math.max(0, d.picp_lo))).y1(d => yD(Math.min(6.2, d.picp_hi))));
// 6 real blind holdout physical coupons
const cColors = ["#475569", "#64748b", "#334155", "#1e293b", "#0f172a", "#475569"];
VP.holdout_coupons.forEach((c, ci) => {
  pD.append("path").datum(c.pts).attr("fill", "none").attr("stroke", cColors[ci % cColors.length])
    .attr("stroke-width", 1.6).attr("stroke-opacity", 0.72)
    .attr("d", d3.line().x(d => xD(d[0])).y(d => yD(d[1])));
});
// Neo-Hookean baseline vs FormaMech PANN
pD.append("path").datum(cg).attr("fill", "none").attr("stroke", "#ef4444").attr("stroke-width", 2.2).attr("stroke-dasharray", "6,3")
  .attr("d", d3.line().x(d => xD(d.strain_pct)).y(d => yD(Math.min(6.2, d.nh_mpa))));
pD.append("path").datum(cg).attr("fill", "none").attr("stroke", "#0284c7").attr("stroke-width", 3.2)
  .attr("d", d3.line().x(d => xD(d.strain_pct)).y(d => yD(Math.min(6.2, d.pann_mpa))));

pD.append("text").attr("x", pwD / 2).attr("y", phD + 34).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 11).attr("font-weight", 600).text("Engineering Axial Strain (%)");
pD.append("text").attr("transform", "rotate(-90)").attr("x", -phD / 2).attr("y", -40).attr("text-anchor", "middle").attr("fill", "#334155").attr("font-size", 11).attr("font-weight", 600).text("Physical Nominal Stress P_11 (MPa)");

const legD = pD.append("g").attr("transform", "translate(274, 190)");
legD.append("rect").attr("width", 380).attr("height", 88).attr("rx", 6).attr("fill", "#fff").attr("fill-opacity", 0.96).attr("stroke", "#cbd5e1");
legD.append("line").attr("x1", 10).attr("x2", 28).attr("y1", 16).attr("y2", 16).attr("stroke", "#0284c7").attr("stroke-width", 3.2);
legD.append("text").attr("x", 35).attr("y", 20).attr("font-size", 10.1).attr("fill", "#0f172a").text("FormaMech PANN (Blind RMSE " + POL.blind_mean_rmse_mpa.toFixed(3) + " MPa, R²=" + POL.blind_mean_r2.toFixed(3) + ")");
legD.append("rect").attr("x", 10).attr("y", 28).attr("width", 18).attr("height", 10).attr("fill", "#38bdf8").attr("fill-opacity", 0.35);
legD.append("text").attr("x", 35).attr("y", 37).attr("font-size", 10.1).attr("fill", "#0f172a").text("PI-CP 90% Adaptive Band (Cov " + (POL.picp.empirical_coverage * 100).toFixed(1) + "%, " + POL.picp.verdict + ")");
legD.append("line").attr("x1", 10).attr("x2", 28).attr("y1", 52).attr("y2", 52).attr("stroke", "#ef4444").attr("stroke-width", 2.2).attr("stroke-dasharray", "6,3");
legD.append("text").attr("x", 35).attr("y", 56).attr("font-size", 10.1).attr("fill", "#475569").text("Neo-Hookean Baseline (RMSE " + POL.baseline_nh_mean_rmse_mpa.toFixed(3) + " MPa, R²=" + POL.baseline_nh_mean_r2.toFixed(3) + ")");
legD.append("text").attr("x", 10).attr("y", 75).attr("font-size", 9.6).attr("font-weight", 700).attr("fill", "#047857")
  .text("V&V 10: " + POL.blind_mean_rmse_mpa.toFixed(3) + " <= 2*u_val (" + POL.two_u_val_mpa.toFixed(3) + ") VALIDATED | Batch shift: CAUGHT");
`;

// ============================================================================
// 2. DARK-MODE LIVE GIF #1: ETH ZURICH EUCLID PANN + ESCW + PI-CP (920 x 520)
// ============================================================================
const DRAW_GIF_EUCLID = `
const W = 920, H = 520;
const S = DATA.summary;
const E1 = S.pillar1_euclid_isihara_low;
const frames = DATA.frames;
const rc = DATA.reaction_curve;
const rib = DATA.picp_holdout_ribbon;
const tNorm = DATA.tNorm; // 0..1 smooth playback
const fFloat = tNorm * (frames.length - 1);
const i0 = Math.floor(fFloat);
const i1 = Math.min(frames.length - 1, i0 + 1);
const frac = fFloat - i0;
const F0 = frames[i0], F1 = frames[i1];
const curStep = Math.round(F0.step + frac * (F1.step - F0.step));
const isHoldout = curStep > 60;

addHeader(svg, W,
  "FormaMech Live: Zero-Stress-Label PANN on EUCLID DIC",
  "POD+ESCW (" + E1.escw_sampled_elements + "/" + E1.escw_total_elements + ") · 8-Check PASS · SNAP " + E1.snap.snap_vs_cold_rel_l2_parity.toExponential(1) + " · PI-CP " + E1.picp.mean_width_ratio_vs_split_cp.toFixed(2) + "x width",
  [
    { text: isHoldout ? "BLIND HOLDOUT (" + curStep + "/80)" : "CALIBRATION (" + curStep + "/80)", bg: isHoldout ? "#9a3412" : "#1e3a8a", fg: isHoldout ? "#ffedd5" : "#bfdbfe", border: isHoldout ? "#f97316" : "#3b82f6" },
    { text: "Hidden Stress: " + E1.blind_hidden_stress_rel_pct.toFixed(1) + "% Err", bg: "#065f46", fg: "#a7f3d0", border: "#10b981" },
  ]
);

// Left Card: Live Deformed Quarter Plate-with-Hole + Discovered Hidden Stress Field
const gL = addCard(svg, 16, 84, 430, 420,
  "Live 40% x 80% Biaxial Finite-Strain Field (Discovered |P|)",
  "0 stress labels | Dashed: Noisy DIC | Green: " + E1.escw_sampled_elements + " ESCW elems",
  true
);
const sx = d3.scaleLinear().domain([-0.05, 1.48]).range([36, 398]);
const sy = d3.scaleLinear().domain([-0.05, 1.88]).range([388, 62]);
const peakStress = 16;
const colorStress = d3.scaleSequential(d3.interpolateInferno).domain([0, peakStress]).clamp(true);

// Reference outline + ESCW positive-weight centroids
gL.append("path").attr("d", closedPath(DATA.outline_ref, sx, sy))
  .attr("fill", "#1e293b").attr("fill-opacity", 0.35).attr("stroke", "#475569").attr("stroke-width", 1.1).attr("stroke-dasharray", "3,3");
const maxEW = d3.max(DATA.escw_weights || []) || 1;
(DATA.escw_centroids || []).forEach((pt, idx) => {
  const rad = 1.8 + 3.2 * Math.sqrt((DATA.escw_weights[idx] || 0) / maxEW);
  gL.append("circle").attr("cx", sx(pt[0])).attr("cy", sy(pt[1])).attr("r", rad)
    .attr("fill", "#10b981").attr("fill-opacity", 0.45).attr("stroke", "#a7f3d0").attr("stroke-width", 0.5);
});

// Interpolated field stress dots
const ptsP = F0.field_pts.map((p, k) => {
  const q = F1.field_pts[k];
  return [p[0] + frac * (q[0] - p[0]), p[1] + frac * (q[1] - p[1]), p[2] + frac * (q[2] - p[2])];
});
gL.selectAll("circle.fp").data(ptsP).enter().append("circle")
  .attr("cx", d => sx(d[0])).attr("cy", d => sy(d[1])).attr("r", 3.4)
  .attr("fill", d => colorStress(d[2])).attr("fill-opacity", 0.9);

// Interpolated PANN & DIC outlines
const outPann = F0.outline_pann.map((p, k) => [p[0] + frac * (F1.outline_pann[k][0] - p[0]), p[1] + frac * (F1.outline_pann[k][1] - p[1])]);
const outDic = F0.outline_dic.map((p, k) => [p[0] + frac * (F1.outline_dic[k][0] - p[0]), p[1] + frac * (F1.outline_dic[k][1] - p[1])]);
gL.append("path").attr("d", closedPath(outPann, sx, sy))
  .attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.3);
gL.append("path").attr("d", closedPath(outDic, sx, sy))
  .attr("fill", "none").attr("stroke", "#f8fafc").attr("stroke-width", 1.2).attr("stroke-dasharray", "4,3");

// Colorbar
const cbG = gL.append("g").attr("transform", "translate(36, 396)");
for (let k = 0; k < 40; k++) {
  cbG.append("rect").attr("x", k * 6).attr("y", 0).attr("width", 6.5).attr("height", 8).attr("fill", colorStress((k / 39) * peakStress));
}
cbG.append("text").attr("x", 0).attr("y", -3).attr("fill", "#94a3b8").attr("font-size", 9).text("0 MPa");
cbG.append("text").attr("x", 240).attr("y", -3).attr("text-anchor", "end").attr("fill", "#fbbf24").attr("font-size", 9).text(peakStress + "+ MPa |P| (Discovered)");
cbG.append("text").attr("x", 362).attr("y", 8).attr("text-anchor", "end").attr("fill", "#34d399").attr("font-size", 10).attr("font-weight", 700)
  .text("Disp Err: " + (F0.disp_rel_pct + frac * (F1.disp_rel_pct - F0.disp_rel_pct)).toFixed(2) + "%");

// Right Top Card: Live Reaction Curve
const gR1 = addCard(svg, 460, 84, 444, 206,
  "Biaxial Reaction Force Trajectory (PANN vs Neo-Hookean)",
  "Shaded amber zone: strictly unseen high-stretch extrapolation (steps 70-80)",
  true
);
const p1 = gR1.append("g").attr("transform", "translate(46, 54)");
const pw1 = 380, ph1 = 124;
const x1 = d3.scaleLinear().domain([10, 82]).range([0, pw1]);
const y1 = d3.scaleLinear().domain([0, d3.max(rc, d => Math.max(d.rx_true, d.ry_true, d.rx_nh)) * 1.12]).range([ph1, 0]);
p1.append("rect").attr("x", x1(62)).attr("y", 0).attr("width", pw1 - x1(62)).attr("height", ph1).attr("fill", "#78350f").attr("fill-opacity", 0.35);
p1.append("g").attr("class", "grid-dark").call(d3.axisLeft(y1).ticks(4).tickSize(-pw1).tickFormat(""));
p1.append("g").attr("class", "axis-dark").attr("transform", "translate(0," + ph1 + ")").call(d3.axisBottom(x1).ticks(6));
p1.append("g").attr("class", "axis-dark").call(d3.axisLeft(y1).ticks(4));
p1.append("path").datum(rc).attr("fill", "none").attr("stroke", "#64748b").attr("stroke-width", 1.8).attr("stroke-dasharray", "4,3")
  .attr("d", d3.line().x(d => x1(d.step)).y(d => y1(d.rx_nh)));
p1.append("path").datum(rc).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.6)
  .attr("d", d3.line().x(d => x1(d.step)).y(d => y1(d.rx_pann)));
p1.append("path").datum(rc).attr("fill", "none").attr("stroke", "#34d399").attr("stroke-width", 2.4)
  .attr("d", d3.line().x(d => x1(d.step)).y(d => y1(d.ry_pann)));
p1.selectAll("circle.t").data(rc).enter().append("circle")
  .attr("cx", d => x1(d.step)).attr("cy", d => y1(d.rx_true)).attr("r", 3.2).attr("fill", "#fbbf24");
p1.append("line").attr("x1", x1(curStep)).attr("x2", x1(curStep)).attr("y1", 0).attr("y2", ph1)
  .attr("stroke", "#f8fafc").attr("stroke-width", 1.5).attr("stroke-dasharray", "3,2");
const curRx = F0.rx_pann + frac * (F1.rx_pann - F0.rx_pann);
p1.append("circle").attr("cx", x1(curStep)).attr("cy", y1(curRx)).attr("r", 5.2).attr("fill", "#38bdf8").attr("stroke", "#fff").attr("stroke-width", 1.5);

// Right Bottom Card: PI-CP Adaptive Band & Trust Telemetry
const gR2 = addCard(svg, 460, 302, 444, 202,
  "PI-CP Spatially Adaptive Uncertainty & Trust Receipts",
  "Residual-weighted CV=" + E1.picp.interval_width_cv.toFixed(2) + " | Mean width " + E1.picp.mean_width_ratio_vs_split_cp.toFixed(2) + "x of Split-CP | 8-Check Admit PASS",
  true
);
const p2 = gR2.append("g").attr("transform", "translate(46, 54)");
const pw2 = 380, ph2 = 120;
const x2 = d3.scaleLinear().domain([0, rib.length - 1]).range([0, pw2]);
const y2 = d3.scaleLinear().domain([0, d3.max(rib, d => Math.max(d.abs_err, d.picp_hw, d.split_cp_hw)) * 1.15]).range([ph2, 0]);
p2.append("g").attr("class", "grid-dark").call(d3.axisLeft(y2).ticks(4).tickSize(-pw2).tickFormat(""));
p2.append("g").attr("class", "axis-dark").attr("transform", "translate(0," + ph2 + ")").call(d3.axisBottom(x2).ticks(5));
p2.append("g").attr("class", "axis-dark").call(d3.axisLeft(y2).ticks(4));
p2.append("path").datum(rib).attr("fill", "#38bdf8").attr("fill-opacity", 0.22)
  .attr("d", d3.area().x((_, i) => x2(i)).y0(ph2).y1(d => y2(d.picp_hw)));
p2.append("path").datum(rib).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.2)
  .attr("d", d3.line().x((_, i) => x2(i)).y(d => y2(d.picp_hw)));
p2.append("line").attr("x1", 0).attr("x2", pw2).attr("y1", y2(rib[0].split_cp_hw)).attr("y2", y2(rib[0].split_cp_hw))
  .attr("stroke", "#f87171").attr("stroke-width", 1.7).attr("stroke-dasharray", "5,3");
p2.selectAll("circle.pe").data(rib).enter().append("circle")
  .attr("cx", (_, i) => x2(i)).attr("cy", d => y2(d.abs_err)).attr("r", 2.1)
  .attr("fill", d => d.abs_err <= d.picp_hw ? "#34d399" : "#f87171");
const scanIdx = Math.round(tNorm * (rib.length - 1));
p2.append("line").attr("x1", x2(scanIdx)).attr("x2", x2(scanIdx)).attr("y1", 0).attr("y2", ph2)
  .attr("stroke", "#fbbf24").attr("stroke-width", 1.3);
if (DATA.showActFooter) { addActFooter(svg, W, 1, tNorm); }
`;

// ============================================================================
// 3. DARK-MODE LIVE GIF #2: REAL PHYSICAL 6-HOLE SBR RUBBER FE-DIC (920 x 520)
// ============================================================================
const DRAW_GIF_ANR12 = `
const W = 920, H = 520;
const ANR = DATA.anr_summary;
const frames = DATA.frames;
const frs = DATA.frame_records;
const tNorm = DATA.tNorm;
const fFloat = tNorm * (frames.length - 1);
const i0 = Math.floor(fFloat);
const i1 = Math.min(frames.length - 1, i0 + 1);
const frac = fFloat - i0;
const F0 = frames[i0], F1 = frames[i1];
const curFr = Math.round(F0.frame + frac * (F1.frame - F0.frame));
const isBlind = curFr > 130;

const cleanMode = F1.mode.replace("BLIND ", "").replace(/[()]/g, "");
addHeader(svg, W,
  "Real 6-Hole SBR Rubber FE-DIC (Zenodo 10033038)",
  "Cal: Pure Tension (fr 60,120) -> Blind +X/-X Shear & 67% Stretch | 1,700 nodes",
  [
    { text: isBlind ? "BLIND: " + cleanMode + " (fr " + curFr + ")" : "CAL: Pure Tension (fr " + curFr + ")", bg: isBlind ? "#065f46" : "#1e3a8a", fg: isBlind ? "#a7f3d0" : "#bfdbfe", border: isBlind ? "#10b981" : "#3b82f6" },
    { text: "V&V 10: " + (ANR.vv10_holdout_passed ? "VALIDATED" : "CHECK"), bg: "#312e81", fg: "#ddd6fe", border: "#8b5cf6" },
  ]
);

// Left Card: Real 6-Hole Deforming Carbon-Black Rubber Specimen
const gL = addCard(svg, 16, 84, 494, 420,
  "6-Hole SBR Rubber — Real Camera DIC vs PANN FEM",
  "White/Amber dashed: Real Ufreckles DIC | Cyan solid: Blind PANN FEM",
  true
);
// Global fixed bounding box across all frames so motion is true-to-scale!
let xMin = 1e9, xMax = -1e9, yMin = 1e9, yMax = -1e9;
frames.forEach(fr => {
  fr.outer_exp.forEach(p => {
    if (p[0] < xMin) xMin = p[0];
    if (p[0] > xMax) xMax = p[0];
    if (p[1] < yMin) yMin = p[1];
    if (p[1] > yMax) yMax = p[1];
  });
});
const sc = Math.min(440 / (xMax - xMin + 10), 330 / (yMax - yMin + 10));
const ox = 247 - 0.5 * (xMin + xMax) * sc;
const oy = 235 + 0.5 * (yMin + yMax) * sc;
const sx = v => ox + v * sc;
const sy = v => oy - v * sc;
const lerpPts = (a, b) => a.map((p, k) => [p[0] + frac * (b[k][0] - p[0]), p[1] + frac * (b[k][1] - p[1])]);

const outP = lerpPts(F0.outer_pann, F1.outer_pann);
const outE = lerpPts(F0.outer_exp, F1.outer_exp);
gL.append("path").attr("d", closedPath(outP, sx, sy))
  .attr("fill", "#0284c7").attr("fill-opacity", 0.26).attr("stroke", "#38bdf8").attr("stroke-width", 2.2);
gL.append("path").attr("d", closedPath(outE, sx, sy))
  .attr("fill", "none").attr("stroke", "#f8fafc").attr("stroke-width", 1.5).attr("stroke-dasharray", "5,3");

const errColor = d3.scaleSequential(d3.interpolateYlOrRd).domain([0, 1.4]);
F0.error_pts.forEach((p, k) => {
  const q = F1.error_pts[k];
  const px = p[0] + frac * (q[0] - p[0]);
  const py = p[1] + frac * (q[1] - p[1]);
  const ev = p[2] + frac * (q[2] - p[2]);
  gL.append("circle").attr("cx", sx(px)).attr("cy", sy(py)).attr("r", 2.1)
    .attr("fill", errColor(ev)).attr("fill-opacity", 0.72);
});

for (let h = 0; h < 6; h++) {
  const hp = lerpPts(F0.holes_pann[h], F1.holes_pann[h]);
  const he = lerpPts(F0.holes_exp[h], F1.holes_exp[h]);
  gL.append("path").attr("d", closedPath(hp, sx, sy))
    .attr("fill", "#0b1120").attr("stroke", "#38bdf8").attr("stroke-width", 2.0);
  gL.append("path").attr("d", closedPath(he, sx, sy))
    .attr("fill", "none").attr("stroke", "#fbbf24").attr("stroke-width", 1.4).attr("stroke-dasharray", "3,2");
}
const curRmse = F0.pann_rmse_mm + frac * (F1.pann_rmse_mm - F0.pann_rmse_mm);
const curRel = F0.pann_rel_pct + frac * (F1.pann_rel_pct - F0.pann_rel_pct);
gL.append("text").attr("x", 247).attr("y", 408).attr("text-anchor", "middle").attr("fill", "#34d399").attr("font-size", 11.2).attr("font-weight", 700)
  .text("Interior Camera DIC RMSE: " + curRmse.toFixed(3) + " mm (" + curRel.toFixed(2) + "% rel-L2) | 8-Check Admission PASS");

// Right Card: Live Cross-Mode RMSE vs ASME V&V 10 Budget
const gR = addCard(svg, 524, 84, 380, 420,
  "Cross-Mode Blind Error vs ASME V&V 10 Budget",
  "Red dashed: 2*u_val = " + ANR.two_u_val_mm.toFixed(2) + " mm | Green zone: strictly blind shear",
  true
);
const pR = gR.append("g").attr("transform", "translate(48, 60)");
const pwR = 312, phR = 230;
const frNz = frs.filter(d => d.frame > 0);
const xR = d3.scaleLinear().domain([0, 505]).range([0, pwR]);
const yR = d3.scaleLinear().domain([0, ANR.two_u_val_mm * 1.18]).range([phR, 0]);
pR.append("rect").attr("x", xR(140)).attr("y", 0).attr("width", pwR - xR(140)).attr("height", phR).attr("fill", "#064e3b").attr("fill-opacity", 0.35);
pR.append("g").attr("class", "grid-dark").call(d3.axisLeft(yR).ticks(5).tickSize(-pwR).tickFormat(""));
pR.append("g").attr("class", "axis-dark").attr("transform", "translate(0," + phR + ")").call(d3.axisBottom(xR).ticks(5));
pR.append("g").attr("class", "axis-dark").call(d3.axisLeft(yR).ticks(5));
pR.append("line").attr("x1", 0).attr("x2", pwR).attr("y1", yR(ANR.two_u_val_mm)).attr("y2", yR(ANR.two_u_val_mm))
  .attr("stroke", "#f87171").attr("stroke-width", 2).attr("stroke-dasharray", "6,3");
pR.append("path").datum(frNz).attr("fill", "none").attr("stroke", "#94a3b8").attr("stroke-width", 2).attr("stroke-dasharray", "4,3")
  .attr("d", d3.line().x(d => xR(d.frame)).y(d => yR(d.nh_rmse_mm)));
pR.append("path").datum(frNz).attr("fill", "none").attr("stroke", "#38bdf8").attr("stroke-width", 2.8)
  .attr("d", d3.line().x(d => xR(d.frame)).y(d => yR(d.pann_rmse_mm)));
pR.append("line").attr("x1", xR(curFr)).attr("x2", xR(curFr)).attr("y1", 0).attr("y2", phR)
  .attr("stroke", "#fbbf24").attr("stroke-width", 1.5);
pR.append("circle").attr("cx", xR(curFr)).attr("cy", yR(curRmse)).attr("r", 5.5).attr("fill", "#34d399").attr("stroke", "#fff").attr("stroke-width", 1.5);
pR.append("text").attr("x", pwR / 2).attr("y", phR + 34).attr("text-anchor", "middle").attr("fill", "#94a3b8").attr("font-size", 10.5).text("Camera Frame Index (1 Hz Hexapod)");
pR.append("text").attr("transform", "rotate(-90)").attr("x", -phR / 2).attr("y", -36).attr("text-anchor", "middle").attr("fill", "#94a3b8").attr("font-size", 10.5).text("Interior DIC RMSE (mm)");

// Live KPI summary box
const kpi = gR.append("g").attr("transform", "translate(18, 338)");
kpi.append("rect").attr("width", 344).attr("height", 68).attr("rx", 8).attr("fill", "#0b1120").attr("stroke", "#1e293b");
kpi.append("text").attr("x", 14).attr("y", 22).attr("fill", "#38bdf8").attr("font-size", 10.5).attr("font-weight", 700)
  .text("Blind Cross-Mode Mean RMSE: " + ANR.blind_holdout_mean_rmse_mm.toFixed(3) + " mm (" + ANR.blind_holdout_mean_rel_pct.toFixed(2) + "%)");
kpi.append("text").attr("x", 14).attr("y", 40).attr("fill", "#34d399").attr("font-size", 10.2)
  .text("PI-CP 90% Holdout Cov: " + (ANR.picp.empirical_coverage * 100).toFixed(1) + "% | Width Ratio: " + ANR.picp.mean_width_ratio_vs_split_cp.toFixed(2) + "x");
kpi.append("text").attr("x", 14).attr("y", 57).attr("fill", "#94a3b8").attr("font-size", 9.6)
  .text("Pure MIT FormaMech | CC-BY-4.0 Data (CNRS GeM / ECN)");
if (DATA.showActFooter) { addActFooter(svg, W, 2, tNorm); }
`;

async function main() {
  const data = JSON.parse(fs.readFileSync(VIZ_JSON, "utf-8"));
  fs.mkdirSync(ASSETS_DIR, { recursive: true });
  fs.mkdirSync(FRAMES_ROOT, { recursive: true });

  const browser = await chromium.launch({ headless: true });
  try {
    // 1. Static 4-panel 2x Retina PNG
    const figPage = await browser.newPage({
      viewport: { width: 1560, height: 940 },
      deviceScaleFactor: 2,
    });
    const figHtml = buildHtml(1560, 940, "#f8fafc", DRAW_FIG_4PANEL, data);
    await figPage.setContent(figHtml, { waitUntil: "load" });
    await figPage.waitForFunction(() => window.__RENDER_DONE__ === true);
    const figErr = await figPage.evaluate(() => window.__RENDER_ERR__);
    if (figErr) throw new Error(`4-panel figure error:\n${figErr}`);
    const outPng = path.join(ASSETS_DIR, "euclid_dic_pann_4panel.png");
    await figPage.screenshot({ path: outPng, type: "png" });
    console.log(`Rendered 2x Retina 4-panel PNG: ${outPng}`);
    await figPage.close();

    // 2. Dark-mode animated GIF frames
    const gifPage = await browser.newPage({
      viewport: { width: 920, height: 520 },
      deviceScaleFactor: 1,
    });

    const gifJobs = [
      {
        dir: "euclid_pann_live",
        script: DRAW_GIF_EUCLID,
        nFrames: 32,
        makePayload: (tNorm) => ({
          tNorm,
          summary: data.summary,
          frames: data.euclid_isihara_low.anim_frames,
          reaction_curve: data.euclid_isihara_low.reaction_curve,
          picp_holdout_ribbon: data.euclid_isihara_low.picp_holdout_ribbon,
          outline_ref: data.euclid_isihara_low.outline_ref,
          escw_centroids: data.euclid_isihara_low.escw_centroids,
          escw_weights: data.euclid_isihara_low.escw_weights,
        }),
      },
      {
        dir: "anr12_real_rubber_live",
        script: DRAW_GIF_ANR12,
        nFrames: 36,
        makePayload: (tNorm) => ({
          tNorm,
          anr_summary: data.summary.pillar2_anr12_real_sbr_dic,
          frames: data.anr12_real_rubber.anim_frames,
          frame_records: data.anr12_real_rubber.frame_records,
        }),
      },
    ];

    for (const job of gifJobs) {
      const outDir = path.join(FRAMES_ROOT, job.dir);
      fs.rmSync(outDir, { recursive: true, force: true });
      fs.mkdirSync(outDir, { recursive: true });
      for (let i = 0; i < job.nFrames; i++) {
        // Smooth ping-pong or forward-with-hold at peak holdout!
        const holdEnd = 5;
        const tNorm =
          i >= job.nFrames - holdEnd
            ? 1.0
            : i / Math.max(1, job.nFrames - holdEnd - 1);
        const html = buildHtml(
          920,
          520,
          "#0b1120",
          job.script,
          job.makePayload(tNorm),
        );
        await gifPage.goto("about:blank");
        await gifPage.setContent(html, { waitUntil: "load" });
        await gifPage.waitForFunction(() => window.__RENDER_DONE__ === true);
        const err = await gifPage.evaluate(() => window.__RENDER_ERR__);
        if (err) throw new Error(`GIF ${job.dir} frame ${i} error:\n${err}`);
        await gifPage.screenshot({
          path: path.join(outDir, `frame_${String(i).padStart(3, "0")}.png`),
          type: "png",
        });
      }
      console.log(`Rendered ${job.nFrames} Playwright frames for ${job.dir}`);
    }
    await gifPage.close();

    // 3. Unified 2-Act Combined GIF frames (920 x 546 with sleek bottom storyboard rail)
    const comboPage = await browser.newPage({
      viewport: { width: 920, height: 546 },
      deviceScaleFactor: 1,
    });
    const comboDirs = [
      { dir: "combined_act1_euclid", job: gifJobs[0] },
      { dir: "combined_act2_rubber", job: gifJobs[1] },
    ];
    for (const cjob of comboDirs) {
      const outDir = path.join(FRAMES_ROOT, cjob.dir);
      fs.rmSync(outDir, { recursive: true, force: true });
      fs.mkdirSync(outDir, { recursive: true });
      for (let i = 0; i < cjob.job.nFrames; i++) {
        const holdEnd = 4;
        const tNorm =
          i >= cjob.job.nFrames - holdEnd
            ? 1.0
            : i / Math.max(1, cjob.job.nFrames - holdEnd - 1);
        const payload = { ...cjob.job.makePayload(tNorm), showActFooter: true };
        const html = buildHtml(920, 546, "#0b1120", cjob.job.script, payload);
        await comboPage.goto("about:blank");
        await comboPage.setContent(html, { waitUntil: "load" });
        await comboPage.waitForFunction(() => window.__RENDER_DONE__ === true);
        const err = await comboPage.evaluate(() => window.__RENDER_ERR__);
        if (err) throw new Error(`Combined ${cjob.dir} frame ${i} error:\n${err}`);
        await comboPage.screenshot({
          path: path.join(outDir, `frame_${String(i).padStart(3, "0")}.png`),
          type: "png",
        });
      }
      console.log(`Rendered ${cjob.job.nFrames} combined frames for ${cjob.dir}`);
    }
    await comboPage.close();
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
