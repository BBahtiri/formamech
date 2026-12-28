# Use FormaMech from an AI agent

An agent reaches the same capabilities, budgets and receipts as the Workbench. The operating guide for agents is [AGENTS.md](https://github.com/BBahtiri/formamech/blob/main/AGENTS.md), and the harness is described in [v0.4 Agent Harness](v4-agent-harness.md).

## Option A — Model Context Protocol (`MCP`, `stdio` & Stateless Streamable HTTP)

Install FormaMech with MCP support from PyPI:

```bash
pip install "formamech[all-mit]"
```

Choose the **tool profile** matching your AI agent:
- **`--profile oracle` (Recommended for AI CAD & Engineering Agents):** Clean **5-primitive Sensitivity MCP Oracle** composable with `build123d-mcp` / `freecad-mcp`:
  1. `verify_cad_physics` — Import STEP/CRG, evaluate certified `L0` NFCP/CRE (or auto-escalate OOD / `HIGH` risk tier to exact `L1` 3D FEM), and return a signed Credibility Passport + hotspot `CanonicalFaceID`.
  2. `compute_brep_sensitivities` — Compute ranked face- and feature-level structural gradients ($\partial \sigma_{\max}/\partial \theta_k$, $\partial C / \partial \theta_k$) so the CAD agent knows *which* fillet, rib, or wall to modify instead of guessing blindly.
  3. `discover_material_from_test` — Run zero-FEM EUCLID / PANN discovery + active next-lab-test recommendation under strict ASME V&V 10 separation.
  4. `export_qualified_twin` — Export parity-verified `webgpu` / `fmi3` / `c99` / `efmi` runtimes strictly gated by qualification status (`--require-qualified`).
  5. `audit_credibility_passport` — Verify RFC 8785 + DSSE signatures and emit an evidence dossier laid out like ASME V&V 40 / EU AI Act Annex IV documentation (a template, not a certification).
- **`--profile full`:** Legacy 18-tool progressive discovery catalog (`discover_capabilities`, `describe_capability`, `invoke_capability`, `session_status`, `describe_state_machines`, plus direct CAD/FEM/optimization/verification tools), 6 read-only resources (`formamech://capabilities`, `formamech://state-machines`, `formamech://session/status`, `formamech://session/ledger`, `formamech://workspace/tree`, `formamech://artifact/{relpath}`), and 5 engineering prompts.
- **`--profile combined`:** Exposes both the 5-primitive Sensitivity Oracle and the full progressive catalog simultaneously.

### 1. Connect via `stdio` (Claude Code, Claude Desktop, Cursor, Windsurf, Codex)

The workspace folder must exist before the server starts. Start it once to see that it runs:

```bash
mkdir -p formamech-workspace
formamech mcp serve --profile oracle --workspace ./formamech-workspace --max-dofs 150000
```

**Claude Code (one command):**

```bash
claude mcp add formamech -- formamech mcp serve --profile oracle --workspace ./formamech-workspace --max-dofs 150000
```

**Cursor / Claude Desktop / Generic MCP Client (`mcp.json` / `claude_desktop_config.json`):**

```json
{
  "mcpServers": {
    "formamech": {
      "command": "formamech",
      "args": [
        "mcp",
        "serve",
        "--profile",
        "oracle",
        "--workspace",
        "/absolute/path/to/formamech-workspace",
        "--max-dofs",
        "150000",
        "--max-fem-solves",
        "16"
      ]
    }
  }
}
```

> **Tip:** If you installed FormaMech inside a virtual environment that is not on your global `PATH`, set `"command"` to the full path of the venv executable (e.g. `"/path/to/.venv/bin/formamech"` on Linux/macOS or `"C:\\path\\to\\.venv\\Scripts\\formamech.exe"` on Windows). Pass `--require-qualified` to fail-closed any prediction lacking a verified qualification manifest.

### 2. Connect via Stateless Streamable HTTP (Multi-Agent / CI / Remote Clients)

The server needs a bearer token. Set your own, or use the one it prints.

```bash
mkdir -p formamech-workspace
export FORMAMECH_MCP_TOKEN="choose-a-long-random-string"
formamech mcp serve \
  --profile oracle \
  --transport http \
  --host 127.0.0.1 \
  --port 8765 \
  --workspace ./formamech-workspace \
  --max-dofs 150000
```

Quick smoke test against the running HTTP endpoint:

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/mcp \
  -H "Authorization: Bearer $FORMAMECH_MCP_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## Option B — Machine-Readable Agent CLI & LLM Tool Schema Exporters

The CAD and solve steps below need `formamech[verify,cad-gpl]` ([installation](installation.md)).

```bash
formamech agent capabilities --domain optimize
formamech agent describe optimize.topology_simp_3d
formamech agent invoke cad.generate_sample_3d --workspace .formamech-runs/study --args-json '{"template":"box"}'
formamech agent invoke fem.solve_3d_solid --workspace .formamech-runs/study --dry-run --args-json '{"youngs_modulus_mpa":100.0}'
formamech agent verify-ledger --workspace .formamech-runs/study
formamech agent export-tools --provider openai --mode progressive
```

## Option C — Python SDK (`FormaMechAgentHarness`)

```python
from piginot.harness import FormaMechAgentHarness, HarnessBudget

harness = FormaMechAgentHarness(
    ".formamech-runs/study",
    budget=HarnessBudget(max_fem_solves=16),
)
caps = harness.invoke("discover.capabilities", {"domain": "cad"})
env = harness.invoke("cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 7.0})
assert env.ok
```

Every invocation returns a fail-closed `HarnessEnvelope` (`ok`, `error_code`, `recovery_hint`, `allowed_next_actions`, `receipt_sha256`) logged to a tamper-evident SHA-256 hash-chained `ledger.jsonl`. A nonlinear solve that did not converge carries an `error_code`, how far it got and the arguments to try next ([Did the solve converge?](convergence.md)).
