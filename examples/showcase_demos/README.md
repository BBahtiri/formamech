# FormaMech Showcase Demo Suite — User Guide

This runnable package provides four self-contained, CPU-fast demonstrations exercising FormaMech's fail-closed verification funnel, autonomous MCP agent harness, zero-approximation SNAP nonlinear FEM preconditioning, and ASME V&V 10 epistemic grounding—plus a Jupyter/Colab notebook ([`formamech_showcase.ipynb`](formamech_showcase.ipynb)) and an interactive browser mode (`Showcase & Credibility Explorer`) in `formamech ui`.

All four demos run end-to-end in **~14 seconds total on 1 CPU thread** with **zero GPU and zero external dataset downloads**, writing all artifacts strictly into gitignored `.formamech-runs/showcase-demos/`.

## Quickstart

```bash
python -m pip install -e ".[cad-gpl,verify,plot,mcp]"

# Run all 4 showcase demos (JSON summaries, receipts, STEP/VTU/GLB, 2x Retina D3+SVG PNGs & dark-mode GIFs)
python -m examples.showcase_demos --demo all --output .formamech-runs/showcase-demos

# Explicitly choose renderer: D3.js + custom SVG + Playwright ('d3') or pure-Python ('matplotlib')
python -m examples.showcase_demos --demo all --renderer d3 --output .formamech-runs/showcase-demos
python -m examples.showcase_demos --demo all --renderer matplotlib --output .formamech-runs/showcase-demos

# Re-render D3+SVG visuals directly from existing JSON summaries without re-running FEM solvers
python -m examples.showcase_demos.render_d3 --run-root .formamech-runs/showcase-demos

# Solve & render all 5 Real 3D WebGL PBR Simulation GIFs (3D neural operator vs. FEM, L-bracket, AI carving->STEP, thermo-warp, modal lug)
python -m examples.showcase_demos.render_sim3d --out-dir .formamech-runs/showcase-demos/sim3d

# Or run any individual demo
python -m examples.showcase_demos --demo fail-closed --output .formamech-runs/showcase-demos
python -m examples.showcase_demos --demo agent-step  --output .formamech-runs/showcase-demos
python -m examples.showcase_demos --demo snap-fem    --output .formamech-runs/showcase-demos
python -m examples.showcase_demos --demo vv10-roi    --output .formamech-runs/showcase-demos
```

Pass `--no-gif` to skip animated GIF rendering for fast CI smoke runs. When `--renderer auto` (default) is used, the CLI renders final 2× Retina 4-panel PNGs (`3120 × 1840`) and dark-mode animated GIFs (`880 × 490`) via [`render_d3_showcase.mjs`](render_d3_showcase.mjs) + [`render_d3.py`](render_d3.py) whenever Node.js + `d3` + `playwright` are installed under `.formamech-runs/d3_renderer/node_modules`, and falls back seamlessly to pure-Python Matplotlib otherwise.

## Demo Map

| Demo | CLI Flag | Runtime (CPU) | What It Demonstrates | Key Emitted Artifacts |
| :--- | :---: | :---: | :--- | :--- |
| **1. Fail-Closed Verification Funnel** | `fail-closed` | `~7–9 s` | 2D envelope & 3D topology OOD refusal (`holed_block` accepted, `mounting_lug` `TOPOLOGY_REFUSED`), `TET4` locking refusal at $\nu = 0.49$, Spectral Warm-Start Repair (`det F: -1.00 -> +0.40`), Tier 1 live P4 DWR adjoints, RFC 8785 Trust Receipt & 1-byte tamper rejection | `fail_closed_summary.json`, `trust_receipt.json`, `tamper_audit.json`, `fail_closed_4panel.png`, `fail_closed_funnel.gif` |
| **2. Autonomous MCP Agent → Certified STEP** | `agent-step` | `~0.7 s` | Progressive discovery, `dry_run` pre-flight, sandbox `SANDBOX_VIOLATION` refusal, MCP FSM `InvalidTransitionError` blocking premature export, FEM-certified 3D SIMP (`20.6 -> 4.7 mJ`), watertight ISO-10303-21 B-Rep STEP (`0` open edges, `1.01 µm` bore err), VTU/GLB, HITL signoff, SHA-256 `ledger.jsonl`, and OpenAI/Anthropic/Gemini/MCP schema export | `certified_bracket.step`, `certified_bracket.glb`, `certified_bracket.vtu`, `ledger.jsonl`, `agent_transcript.md`, `agent_pipeline_4panel.png`, `agent_mcp_replay.gif` |
| **3. Zero-Approximation SNAP FEM** | `snap-fem` | `~3–5 s` | 3D `TET10` Cold Newton (`18` steps) vs. SNAP-Good (`14` classical + `2` neural, `1.8e-16` parity) vs. SNAP-Adversarial (`4` bad rejected + cooldown, `1.4e-16` parity, `0.0` Dirichlet dev), `torch-fem-3d` vs. `scikit-fem-3d` parity, 2D `ServingPath.SNAP_NEWTON` receipt, and honest `N*` break-even curve | `snap_benchmark_summary.json`, `snap_receipt.json`, `snap_zero_approx_4panel.png`, `snap_convergence_race.gif` |
| **4. ASME V&V 10 & 7-Axis Credibility Scorecard** | `vv10-roi` | `~0.1 s` | Live drift `REJECTED` → leakage refusal → active recovery `VALIDATED` loop with strict `numerical_claim_level = "NOT_VERIFIED"` orthogonality, plus unified 18-study 7-axis Credibility Scorecard | `vv10_roi_summary.json`, `credibility_scorecard.json`, `credibility_scorecard.md`, `epistemic_vv10_roi_4panel.png`, `epistemic_vv10_roi_live.gif` |

See [docs/showcase-demos.md](../../docs/showcase-demos.md) for embedded visuals and full walkthroughs, or launch the interactive browser explorer:

```bash
python -m pip install -e ".[cad-gpl,verify,plot,ui,mcp]"
formamech ui --legacy --workspace .formamech-runs/workbench-showcase
# Select Workflow mode -> "Showcase & Credibility Explorer"
```
