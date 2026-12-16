# Claude red-teams a surrogate through MCP

This example lets Claude try to break a trained 3D parametric surrogate. Claude
works only through the FormaMech MCP server, the same tools any MCP client gets:

1. It reads the bundle's envelope (parameter names and ranges, earned claim).
2. It proposes up to four designs where it expects the surrogate to be wrong,
   with one sentence each on why.
3. It runs `surrogate.red_team_3d`, which checks Claude's designs first against
   exact FEM and then searches the rest of the envelope on its own, within the
   same FEM budget.
4. It reports the verdict and every counterexample with its receipt, and says
   which ones its own designs found.
5. If there are counterexamples, it can retrain on them
   (`surrogate.train_parametric_3d` with `extra_designs`), qualify again and
   red-team the new bundle. The script asks you at the terminal before every
   retrain.

The instructions Claude follows are the server's own `red-team-surrogate` MCP
prompt, so another MCP client (Claude Desktop, Claude Code) gets the same
workflow.

## What it costs

- **Claude API tokens**, billed to your Anthropic account. A typical run is
  10 to 20 model turns. The script prints the token totals at the end.
- **FEM solves on your CPU.** On a laptop CPU a 12-solve red team on the
  `holed-block` template takes under a minute at a 10 mm mesh.
  `--max-fem-solves` (default 40) is a hard limit enforced by the MCP server
  for the whole run, whatever Claude asks for.

## Credentials

The key never goes into this repository or into any file the script writes. The
Anthropic SDK finds it on its own:

```text
ant auth login            # browser sign-in with your Claude Console account
# or set an API key for this shell
set ANTHROPIC_API_KEY=...         (Windows cmd)
$env:ANTHROPIC_API_KEY = "..."     (PowerShell)
export ANTHROPIC_API_KEY=...      (bash)
```

The script checks the credentials before it starts the MCP server and stops with
a short message if they do not work.

## Run it

From the repository root:

```text
python -m pip install -e ".[verify,cad-gpl,mcp]" "anthropic[mcp]"

# 1. Train and qualify a small bundle (about 12 FEM solves to train, 3 to qualify)
formamech cad parametric-3d train --template holed-block --count 12 --epochs 150 ^
    --mesh-size-mm 10 --supervise --output .formamech-runs/red-team-demo/bundle
formamech cad parametric-3d qualify .formamech-runs/red-team-demo/bundle --count 3

# 2. Let Claude try to break it
python -m examples.claude_red_team --workspace .formamech-runs/red-team-demo ^
    --bundle bundle --fem-budget 12 ^
    --transcript .formamech-runs/red-team-demo/transcript.md ^
    --summary .formamech-runs/red-team-demo/agent-run.json
```

(`^` continues a line in Windows cmd; use `\` in bash.)

Options:

| Option | Default | Meaning |
|---|---|---|
| `--fem-budget` | 12 | Exact FEM solves for one red-team search |
| `--max-fem-solves` | 40 | Hard FEM limit for the whole run, enforced by the server |
| `--model` | `claude-opus-5-5` | Claude model |
| `--effort` | `high` | How much Claude thinks per turn (`low` to `max`) |
| `--max-turns` | 40 | Stop after this many model turns |
| `--tool-timeout-min` | 60 | Give up on one MCP tool call after this many minutes |
| `--approve-retrain` | off | Retrain without asking at the terminal |
| `--transcript` | none | Markdown log of every step, for review or a showcase |
| `--summary` | none | JSON with the tool calls, token totals and final report |
| `--server-log` | workspace file | Where the server's mesher and CAD output goes |

## What you get

- `red_team.json` next to the bundle, bound to it by hash. The Workbench shows
  it on the Surrogate page (red-team card, fence warnings on predictions), on
  Certify (readiness) and on Deliver (FMU export), and an exported FMU embeds it.
- The session ledger in the workspace, with a receipt for every capability call
  Claude made. `formamech agent verify-ledger --workspace <dir>` checks it.
- The transcript and summary, if you asked for them.

## What it does not mean

A counterexample is a design where the surrogate and exact FEM disagree beyond
the tolerance; the prediction there is not verified. A search that finds no
counterexample is evidence about the designs it tried, not a proof that the
surrogate is right. All of this is numerical verification against discrete FEM,
never experimental validation.

## How it is built

`agent.py` runs a plain Messages API tool loop with the Anthropic Python SDK
(adaptive thinking with summaries shown, prompt caching, and server-side refusal
fallbacks). It talks to `formamech mcp serve` over stdio with the official `mcp`
client and offers Claude five of the server's tools: `invoke_capability`,
`describe_capability`, `inspect_bundle`, `session_status` and `verify_receipt`.
The loop is append-only and returns all tool results of a turn in one message.
`tests/examples/test_claude_red_team_agent.py` tests the loop with a stand-in
client, so it runs without an API key.
