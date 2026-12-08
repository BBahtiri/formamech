"""Render the Run #2 showcase: Plotly 3D pages, custom SVGs, Playwright PNGs (system Chrome)."""
# ruff: noqa: E402, B007, B905, UP031

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from playwright.sync_api import sync_playwright

D = Path(sys.argv[1])
OUT = D / "figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, BLUE, ORANGE, GREEN, RED = (
    "#1f2937",
    "#6b7280",
    "#2563eb",
    "#d97706",
    "#059669",
    "#dc2626",
)
LAYOUT = dict(
    font=dict(family="Inter, Helvetica, Arial", color=INK),
    paper_bgcolor="white",
    plot_bgcolor="white",
    margin=dict(l=60, r=30, t=70, b=55),
)
pages: list[tuple[str, int, int]] = []


def save(fig: go.Figure, name: str, w: int = 1100, h: int = 640) -> None:
    fig.update_layout(width=w, height=h, **LAYOUT)
    (OUT / f"{name}.html").write_text(
        fig.to_html(include_plotlyjs=True, full_html=True), encoding="utf-8"
    )
    pages.append((name, w, h))


# ---- Feature 1: decision map + custom SVG --------------------------------------
f1 = json.loads((D / "feature1.json").read_text(encoding="utf-8"))
qs = f1["queries"]
opts = ["fem_only", "test_time_lora", "retrain", "serve"]
col = {"fem_only": RED, "test_time_lora": ORANGE, "retrain": BLUE, "serve": GREEN}
revs = list(f1["sweep"])
fig = go.Figure()
for oi, o in enumerate(opts):
    xs, ys = [], []
    for ri, r in enumerate(revs):
        for q, ch in zip(qs, f1["sweep"][r]):
            if ch == o:
                xs.append(q)
                ys.append(r)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            name=o,
            marker=dict(color=col[o], size=11, symbol="square"),
        )
    )
fig.update_xaxes(type="log", title="expected queries until the next revision")
fig.update_layout(
    title="Break-even reuse gate: cheapest admissible path per revision kind (measured costs)"
)
save(fig, "f1_decision_map")

c = f1["costs"]
w, h = 1100, 420


def px(q: float) -> float:
    return 70 + (np.log10(q) / 5.0) * (w - 140)


svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter,Helvetica,Arial">',
    f'<rect width="{w}" height="{h}" fill="white"/>',
    f'<text x="70" y="38" font-size="22" font-weight="700" fill="{INK}">Where surrogate reuse starts to pay</text>',
    f'<text x="70" y="62" font-size="13" fill="{MUTED}">T_FEM={c["fem_seconds"] * 1e3:.0f} ms, T_infer={c["inference_seconds"] * 1e3:.1f} ms (CPU shared with a training job), retrain={c["retrain_seconds"]:.1f} s, LoRA={c["lora_adapt_seconds"]:.2f} s, N_cal={c["recalibration_cases"]}</text>',
]
for ri, r in enumerate(revs):
    y = 110 + ri * 70
    svg.append(f'<text x="70" y="{y - 14}" font-size="13" fill="{INK}">{r}</text>')
    prev, start = None, 0
    seq = f1["sweep"][r]
    for i, (q, ch) in (
        enumerate(zip(qs, seq + [None])) if False else enumerate(zip(qs, seq))
    ):
        x0 = px(q)
        x1 = px(qs[i + 1]) if i + 1 < len(qs) else px(qs[-1]) + 4
        svg.append(
            f'<rect x="{x0:.1f}" y="{y}" width="{x1 - x0 + 0.5:.1f}" height="26" rx="2" fill="{col[ch]}"/>'
        )
for dec in range(6):
    x = px(10**dec)
    svg.append(
        f'<line x1="{x:.1f}" y1="95" x2="{x:.1f}" y2="{h - 60}" stroke="#e5e7eb"/><text x="{x:.1f}" y="{h - 40}" font-size="12" text-anchor="middle" fill="{MUTED}">10^{dec}</text>'
    )
lx = 70
for o in opts:
    svg.append(
        f'<rect x="{lx}" y="{h - 24}" width="14" height="14" fill="{col[o]}"/><text x="{lx + 20}" y="{h - 12}" font-size="12" fill="{INK}">{o}</text>'
    )
    lx += 180
svg.append("</svg>")
(OUT / "f1_breakeven_strip.svg").write_text("\n".join(svg), encoding="utf-8")

# ---- Feature 3: CBF closed loop -------------------------------------------------
f3 = json.loads((D / "feature3.json").read_text(encoding="utf-8"))
for name, runs in f3.items():
    fig = go.Figure()
    for k, colr in (("unfiltered", RED), ("filtered", GREEN)):
        r = runs[k]
        t = np.arange(len(r["position"])) * r["dt_s"]
        fig.add_trace(
            go.Scatter(
                x=t, y=r["position"], name=f"{k}", line=dict(color=colr, width=3)
            )
        )
    lim = runs["filtered"].get("limit")
    if lim is not None:
        fig.add_hline(
            y=lim,
            line=dict(color=INK, dash="dash"),
            annotation_text="safe limit (wall)",
        )
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="position (mm)")
    fig.update_layout(
        title=f"Rollout-CBF filter: {name}, true uncertainty outside the nominal estimate"
    )
    save(fig, f"f3_{name}")

# ---- Feature 4: Newton cantilever 3D --------------------------------------------
z = np.load(D / "feature4.npz")
nodes, tets, final = z["nodes"], z["tets"], z["final"]
disp = final - nodes
mag = np.linalg.norm(disp, axis=1)
from collections import Counter

_faces = [
    tuple(sorted(f))
    for t_ in tets
    for f in (
        (t_[0], t_[1], t_[2]),
        (t_[0], t_[1], t_[3]),
        (t_[0], t_[2], t_[3]),
        (t_[1], t_[2], t_[3]),
    )
]
_cnt = Counter(_faces)
tri = np.array([f for f, c_ in _cnt.items() if c_ == 1])  # boundary surface only
fig = go.Figure(
    go.Mesh3d(
        x=final[:, 0],
        y=final[:, 1],
        z=final[:, 2],
        i=tri[:, 0],
        j=tri[:, 1],
        k=tri[:, 2],
        intensity=mag,
        colorscale="Viridis",
        colorbar=dict(title="|u| (mm)"),
        flatshading=False,
        opacity=1.0,
        lighting=dict(ambient=0.6, diffuse=0.8),
    )
)
ghost = go.Scatter3d(
    x=nodes[:, 0],
    y=nodes[:, 1],
    z=nodes[:, 2],
    mode="markers",
    marker=dict(size=1.5, color="#9ca3af"),
    name="undeformed",
    showlegend=True,
)
fig.add_trace(ghost)
fig.update_layout(
    title=f"Newton soft-body cantilever (TET4 mesh, {len(nodes)} nodes), tip dz={z['hist'][-1]:.2f} mm",
    scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.2, y=-1.9, z=0.9))),
)
save(fig, "f4_newton_cantilever_3d", 1100, 620)

fig = go.Figure()
t = np.arange(len(z["hist"])) * 50 * 1e-3
fig.add_trace(
    go.Scatter(
        x=t, y=z["hist"], name="Newton (damped march)", line=dict(color=BLUE, width=3)
    )
)
fig.add_hline(
    y=float(z["beam"]),
    line=dict(color=GREEN, dash="dash"),
    annotation_text=f"Timoshenko beam {float(z['beam']):.2f} mm",
)
fig.add_hline(
    y=float(z["fem_tet4"]),
    line=dict(color=ORANGE, dash="dot"),
    annotation_text=f"FormaMech TET4 FEM {float(z['fem_tet4']):.2f} mm (locks)",
)
fig.update_xaxes(title="pseudo-time (s)")
fig.update_yaxes(title="tip deflection (mm)")
fig.update_layout(
    title="Feature 4: Newton backend against analytic and FormaMech references"
)
save(fig, "f4_newton_convergence")

# ---- Feature 2 (if finished) ----------------------------------------------------
res = D.parent / "amortized_euclid_results.json"
if res.exists():
    r = json.loads(res.read_text(encoding="utf-8"))
    (OUT / "f2_results.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    h = np.array(r["train"]["history"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=h[:, 0], y=100 * h[:, 1], name="train", line=dict(color=BLUE, width=3)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=h[:, 0],
            y=100 * h[:, 2],
            name="validation",
            line=dict(color=ORANGE, width=3),
        )
    )
    fig.update_xaxes(title="epoch")
    fig.update_yaxes(title="relative stress error (%)", type="log")
    fig.update_layout(
        title="Feature 2: amortized operator training on %d FEM-simulated experiments"
        % r["synthetic_n"]
    )
    save(fig, "f2_training")
    names = [c["case"] for c in r["cases"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=names,
            y=[c["untrained_template_rel_pct"] for c in r["cases"]],
            name="untrained template",
            marker_color=RED,
        )
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=[c["amortized_blind_stress_rel_pct"] for c in r["cases"]],
            name="amortized, one forward pass",
            marker_color=GREEN,
        )
    )
    fig.update_yaxes(title="blind stress error on EUCLID data (%)")
    fig.update_layout(
        barmode="group",
        title="Feature 2: EUCLID Isihara dataset (synthetic FEM + DIC noise), claim capped at UNVALIDATED",
    )
    save(fig, "f2_euclid_blind")


def launch_browser(p):  # type: ignore[no-untyped-def]
    """Bundled Chromium if installed, else the system Chrome or Edge, on any OS."""
    args = ["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"]
    attempts = [{}, {"channel": "chrome"}, {"channel": "msedge"}]
    which = shutil.which("google-chrome") or shutil.which("chrome")
    if which:
        attempts.append({"executable_path": which})
    last: Exception | None = None
    for kw in attempts:
        try:
            return p.chromium.launch(args=args, **kw)
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError("no usable Chromium, Chrome or Edge found") from last


# ---- Playwright (system Chrome) -------------------------------------------------
with sync_playwright() as p:
    b = launch_browser(p)
    for name, w_, h_ in pages:
        pg = b.new_page(viewport={"width": w_, "height": h_}, device_scale_factor=2)
        pg.goto((OUT / f"{name}.html").resolve().as_uri())
        pg.wait_for_selector(".main-svg")
        pg.wait_for_timeout(1500)
        pg.screenshot(path=str(OUT / f"{name}.png"))
        pg.close()
    pg = b.new_page(viewport={"width": 1100, "height": 420}, device_scale_factor=2)
    pg.goto((OUT / "f1_breakeven_strip.svg").resolve().as_uri())
    pg.screenshot(path=str(OUT / "f1_breakeven_strip.png"))
    b.close()
print("rendered", [n for n, *_ in pages])
