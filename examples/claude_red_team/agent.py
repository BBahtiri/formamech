"""Claude red-teams a trained FormaMech surrogate through the FormaMech MCP server.

The script starts ``formamech mcp serve`` over stdio, takes the server's own
``red-team-surrogate`` prompt and lets Claude work through the MCP tools: read the
bundle's envelope, propose designs where the surrogate is likely wrong, run
``surrogate.red_team_3d`` (which checks Claude's designs first against exact FEM,
then searches on its own) and report the counterexamples with their receipts.

Retraining on the counterexamples spends training epochs and FEM solves, so the
script asks at the terminal before every ``surrogate.train_parametric_3d`` call
(``--approve-retrain`` skips the question). The MCP server enforces a hard FEM
budget (``--max-fem-solves``) whatever Claude asks for.

Credentials come from the environment and never from this repository: the
Anthropic SDK reads ``ANTHROPIC_API_KEY`` or a profile created with
``ant auth login``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16_000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The MCP tools the agent gets. Every capability, the red team included, runs
# through ``invoke_capability``; the others are read-only.
AGENT_TOOLS = (
    "invoke_capability",
    "describe_capability",
    "inspect_bundle",
    "session_status",
    "verify_receipt",
)
# Capabilities that need the engineer's approval before they run for real.
NEEDS_APPROVAL = frozenset({"surrogate.train_parametric_3d"})

_SYSTEM_TEMPLATE = """\
You are testing a trained FormaMech surrogate model for an engineer, through \
FormaMech's MCP tools. Every FormaMech capability runs through invoke_capability, \
which takes the capability name, its arguments and dry_run.

A design where the surrogate and exact FEM disagree beyond tolerance is a \
counterexample. Report only numbers that tool results give you, with units, and \
cite each counterexample by its id and receipt sha256. A search that finds no \
counterexample is evidence about the designs it tried, not a proof that the \
surrogate is right. Agreement with FEM is numerical verification, never \
experimental validation.

{retrain}

End with a short report for the engineer: the verdict, each counterexample \
(id, design, field and peak-stress error, receipt), which ones came from your \
own proposed designs, and what they should do next."""

_ASK_FIRST = (
    "Retraining spends training epochs and FEM solves, and the engineer approves it "
    "at the terminal when you call it. If they decline, accept it and finish your report."
)
_PRE_APPROVED = (
    "Retraining is already approved for this run (--approve-retrain): when a search "
    "finds counterexamples, dry-run the retrain and then run it, without asking the "
    "engineer first. If it stops with TRAINING_STOPPED_AT_TIME_LIMIT, call it again "
    "with the same arguments until it finishes."
)


def system_prompt(retrain_approved: bool = False) -> str:
    """The agent's instructions; with ``retrain_approved`` it retrains without asking."""
    return _SYSTEM_TEMPLATE.format(
        retrain=_PRE_APPROVED if retrain_approved else _ASK_FIRST
    )


SYSTEM_PROMPT = system_prompt()

Approver = Callable[[str, Mapping[str, Any]], Awaitable[bool]]
Logger = Callable[[str], None]


class McpSession(Protocol):
    """The part of ``mcp.ClientSession`` the agent uses."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> Any: ...


@dataclass
class RunResult:
    """What one agent run produced."""

    stop_reason: str
    turns: int
    final_text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    fallbacks: list[str] = field(default_factory=list)

    def document(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason,
            "turns": self.turns,
            "final_text": self.final_text,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "fallbacks": self.fallbacks,
        }


def claude_tools(
    mcp_tools: Iterable[Any], allowed: Sequence[str] = AGENT_TOOLS
) -> list[dict[str, Any]]:
    """Turn MCP tool descriptors into Messages API tool definitions.

    Tools are kept in ``allowed`` order so the request prefix stays byte-stable
    for prompt caching.
    """
    by_name = {tool.name: tool for tool in mcp_tools}
    missing = [name for name in allowed if name not in by_name]
    if missing:
        raise ValueError(f"MCP server does not offer the tools {missing}")
    return [
        {
            "name": name,
            "description": by_name[name].description or "",
            "input_schema": dict(by_name[name].inputSchema),
        }
        for name in allowed
    ]


def needs_approval(name: str, arguments: Mapping[str, Any]) -> str | None:
    """Return the capability name when this tool call needs the engineer's yes."""
    if name != "invoke_capability" or arguments.get("dry_run") is True:
        return None
    capability = arguments.get("capability")
    if isinstance(capability, str) and capability in NEEDS_APPROVAL:
        return capability
    return None


def tool_text(result: Any) -> str:
    """Join the text content of an MCP ``CallToolResult``."""
    parts = [
        block.text for block in result.content if getattr(block, "type", "") == "text"
    ]
    return "\n".join(parts)


def digest(name: str, arguments: Mapping[str, Any], text: str) -> str:
    """One readable line about a tool result, for the console and the transcript.

    The model always receives the full result; only the log is shortened.
    """
    try:
        payload = json.loads(text)
    except ValueError:
        return text[:300]
    if not isinstance(payload, dict):
        return text[:300]
    if payload.get("ok") is False or "error" in payload:
        code = payload.get("error_code") or payload.get("error")
        message = payload.get("error_message") or payload.get("message")
        return f"refused: {code}: {message}"
    result = payload.get("result")
    if payload.get("dry_run"):
        return f"dry run ok, budget {json.dumps(payload.get('budget'))}"
    if isinstance(result, dict) and "verdict" in result:
        summary = result.get("summary", {})
        found = [c.get("id") for c in result.get("counterexamples", [])]
        return (
            f"verdict {result['verdict']}, counterexamples {found}, "
            f"summary {json.dumps(summary, sort_keys=True)}"
        )
    receipt = payload.get("receipt_sha256")
    keys = sorted(result)[:12] if isinstance(result, dict) else []
    return f"ok, receipt {receipt}, result keys {keys}"


async def run_agent(
    client: Any,
    session: McpSession,
    *,
    tools: list[dict[str, Any]],
    first_message: Any,
    approve: Approver,
    model: str = MODEL,
    effort: str = "high",
    max_turns: int = 40,
    tool_timeout_s: float = 3600.0,
    log: Logger = print,
    system: str = SYSTEM_PROMPT,
) -> RunResult:
    """Run the manual tool-use loop until Claude finishes or a limit is hit.

    ``client`` is an ``anthropic.AsyncAnthropic``. The conversation is append-only:
    each response is added back unchanged, thinking blocks included.
    """
    messages: list[Any] = [first_message]
    usage = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
    run = RunResult(stop_reason="", turns=0, final_text="", usage=usage)
    for turn in range(1, max_turns + 1):
        run.turns = turn
        response = await client.beta.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        _add_usage(usage, response.usage)
        messages.append({"role": "assistant", "content": response.content})
        calls = []
        texts = []
        for block in response.content:
            kind = getattr(block, "type", "")
            if kind == "thinking" and getattr(block, "thinking", ""):
                log(f"[thinking] {block.thinking.strip()}")
            elif kind == "text":
                texts.append(block.text)
                log(f"[claude] {block.text.strip()}")
            elif kind == "tool_use":
                calls.append(block)
            elif kind == "fallback":
                note = f"{block.from_.model} -> {block.to.model}"
                run.fallbacks.append(note)
                log(f"[fallback] {note}")
        if texts:
            run.final_text = "\n".join(texts)
        stop = response.stop_reason
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            run.stop_reason = "refusal"
            log(f"[stop] refused: {getattr(details, 'explanation', None)}")
            return run
        if stop == "max_tokens":
            run.stop_reason = "max_tokens"
            log("[stop] the response hit max_tokens; tool calls were not run")
            return run
        if stop == "pause_turn":
            continue
        if stop != "tool_use" or not calls:
            run.stop_reason = stop or "end_turn"
            return run
        results = []
        for call in calls:
            results.append(
                await _run_tool(session, call, approve, run, log, tool_timeout_s)
            )
        messages.append({"role": "user", "content": results})
    run.stop_reason = "max_turns"
    log(f"[stop] reached --max-turns {max_turns}")
    return run


async def _run_tool(
    session: McpSession,
    call: Any,
    approve: Approver,
    run: RunResult,
    log: Logger,
    timeout_s: float,
) -> dict[str, Any]:
    arguments = dict(call.input) if isinstance(call.input, Mapping) else {}
    log(f"[tool] {call.name} {json.dumps(arguments, sort_keys=True)}")
    record: dict[str, Any] = {"name": call.name, "arguments": arguments}
    run.tool_calls.append(record)
    capability = needs_approval(call.name, arguments)
    if capability is not None and not await approve(capability, arguments):
        record["declined"] = True
        log("[tool] declined by the engineer")
        return {
            "type": "tool_result",
            "tool_use_id": call.id,
            "is_error": True,
            "content": f"The engineer declined to run {capability} now.",
        }
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            session.call_tool(call.name, arguments), timeout=timeout_s
        )
    except TimeoutError:
        record.update(is_error=True, digest=f"timed out after {timeout_s:.0f} s")
        log(f"[result] timed out after {timeout_s:.0f} s")
        return {
            "type": "tool_result",
            "tool_use_id": call.id,
            "is_error": True,
            "content": (
                f"{call.name} gave no answer within {timeout_s:.0f} s. The server may "
                "still be working on it; do not repeat the call, report what you have."
            ),
        }
    text = tool_text(result)
    line = digest(call.name, arguments, text)
    record.update(
        is_error=bool(result.isError),
        seconds=round(time.perf_counter() - started, 1),
        digest=line,
    )
    log(f"[result] {line} ({record['seconds']} s)")
    return {
        "type": "tool_result",
        "tool_use_id": call.id,
        "is_error": bool(result.isError),
        "content": text,
    }


def _add_usage(total: dict[str, int], usage: Any) -> None:
    for key, attribute in (
        ("input", "input_tokens"),
        ("output", "output_tokens"),
        ("cache_write", "cache_creation_input_tokens"),
        ("cache_read", "cache_read_input_tokens"),
    ):
        total[key] += int(getattr(usage, attribute, 0) or 0)


async def terminal_approval(capability: str, arguments: Mapping[str, Any]) -> bool:
    """Ask the engineer at the terminal before a call that spends budget."""
    shown = json.dumps(arguments.get("arguments", {}), sort_keys=True)
    question = f"\nClaude wants to run {capability} with {shown}.\nRun it? [y/N] "
    answer = await asyncio.to_thread(input, question)
    return answer.strip().lower() in {"y", "yes"}


async def always_approve(capability: str, arguments: Mapping[str, Any]) -> bool:
    return True


class Transcript:
    """Write every console line to a Markdown transcript as well."""

    def __init__(self, path: Path | None) -> None:
        self._handle = None if path is None else path.open("w", encoding="utf-8")

    def __call__(self, line: str) -> None:
        print(line, flush=True)
        if self._handle is not None:
            self._handle.write(line + "\n\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()


async def _main(args: argparse.Namespace) -> int:
    import anthropic
    from anthropic.lib.tools.mcp import mcp_message
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    workspace = args.workspace.resolve()
    if not (workspace / args.bundle).is_dir():
        raise SystemExit(f"no bundle directory {args.bundle!r} in {workspace}")
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "formamech",
            "mcp",
            "serve",
            "--workspace",
            str(workspace),
            "--max-fem-solves",
            str(args.max_fem_solves),
        ],
    )
    client = anthropic.AsyncAnthropic()
    try:
        # Check credentials and the model before starting the server; this
        # call is free and fails fast with a clear message.
        await client.models.retrieve(args.model)
    except (anthropic.AuthenticationError, TypeError):
        print(
            "No working Anthropic credentials: run `ant auth login` "
            "or set ANTHROPIC_API_KEY.",
            file=sys.stderr,
        )
        return 2
    except anthropic.NotFoundError:
        print(f"Model {args.model!r} is not available to this key.", file=sys.stderr)
        return 2
    log = Transcript(args.transcript)
    # Mesher and CAD kernel output from the server goes to a log file, so the
    # console shows only the agent's own steps.
    server_log = args.server_log or workspace / "red-team-agent-server.log"
    try:
        with server_log.open("w", encoding="utf-8") as errlog:
            async with (
                stdio_client(server, errlog=errlog) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                tools = claude_tools((await session.list_tools()).tools)
                prompt = await session.get_prompt(
                    "red-team-surrogate",
                    {
                        "workspace_dir": str(workspace),
                        "bundle_dir": args.bundle,
                        "fem_budget": str(args.fem_budget),
                    },
                )
                log(f"# Claude red team: {args.bundle}\n\nmodel {args.model}")
                log(f"[prompt] {getattr(prompt.messages[0].content, 'text', '')}")
                run = await run_agent(
                    client,
                    session,
                    tools=tools,
                    first_message=mcp_message(prompt.messages[0]),
                    approve=always_approve
                    if args.approve_retrain
                    else terminal_approval,
                    model=args.model,
                    effort=args.effort,
                    max_turns=args.max_turns,
                    tool_timeout_s=60.0 * args.tool_timeout_min,
                    log=log,
                    # Told up front, so Claude does not stop to ask for a retrain
                    # the engineer already approved.
                    system=system_prompt(args.approve_retrain),
                )
    finally:
        log.close()
    log_usage = json.dumps(run.usage, sort_keys=True)
    print(f"\n[done] {run.stop_reason} after {run.turns} turns, tokens {log_usage}")
    if args.summary is not None:
        args.summary.write_text(
            json.dumps(run.document(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0 if run.stop_reason == "end_turn" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--bundle", default="bundle", help="bundle dir in workspace")
    parser.add_argument("--fem-budget", type=int, default=12)
    parser.add_argument(
        "--max-fem-solves",
        type=int,
        default=40,
        help="hard FEM budget the MCP server enforces for the whole run",
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--effort", default="high", choices=("low", "medium", "high", "xhigh", "max")
    )
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument(
        "--tool-timeout-min",
        type=float,
        default=60.0,
        help="give up on one MCP tool call after this many minutes",
    )
    parser.add_argument(
        "--approve-retrain",
        action="store_true",
        help="retrain without asking at the terminal",
    )
    parser.add_argument("--transcript", type=Path, default=None)
    parser.add_argument(
        "--server-log",
        type=Path,
        default=None,
        help="where the MCP server's own output goes "
        "(default: red-team-agent-server.log in the workspace)",
    )
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args(argv)
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
