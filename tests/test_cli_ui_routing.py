"""`formamech ui` opens the Workbench; the classic Streamlit interface is behind `--legacy`."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

from piginot import cli


def test_ui_opens_the_workbench_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[argparse.Namespace] = []

    def fake_workbench(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "_workbench", fake_workbench)
    monkeypatch.setattr(
        cli, "_ui_legacy", lambda _a: pytest.fail("legacy interface must not start")
    )
    assert cli.main(["ui", "--headless", "--workspace", "proj"]) == 0
    (args,) = seen
    assert args.workspace == Path("proj")
    assert args.port == 8765
    assert args.no_open is True
    assert args.no_auth is False
    assert args.host == "127.0.0.1"
    assert "--legacy" in capsys.readouterr().err


def test_ui_hands_the_workbench_the_same_options_as_the_workbench_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ui` crashed when `workbench` grew an option that `ui` did not pass on."""
    seen: list[argparse.Namespace] = []

    def fake_workbench(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "_workbench", fake_workbench)
    assert cli.main(["ui"]) == 0
    assert cli.main(["workbench"]) == 0
    from_ui, from_workbench = seen
    assert vars(from_ui) == vars(from_workbench)


def test_ui_passes_a_chosen_port_to_the_workbench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[argparse.Namespace] = []

    def fake_workbench(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "_workbench", fake_workbench)
    assert cli.main(["ui", "--port", "9100"]) == 0
    assert seen[0].port == 9100


def test_ui_warns_that_bundle_only_applies_to_the_classic_interface(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_workbench", lambda _a: 0)
    assert cli.main(["ui", "--bundle", "b"]) == 0
    assert "--bundle only applies to --legacy" in capsys.readouterr().err


def test_ui_legacy_runs_streamlit_on_its_own_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    class Done:
        returncode = 0

    def fake_run(cmd: list[str], check: bool = False) -> Done:
        commands.append(cmd)
        return Done()

    monkeypatch.setattr(cli, "_workbench", lambda _a: pytest.fail("not the Workbench"))
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: object())
    assert cli.main(["ui", "--legacy", "--headless", "--bundle", "b"]) == 0
    (cmd,) = commands
    assert "streamlit" in cmd
    assert cmd[cmd.index("--server.port") + 1] == "8501"
    assert cmd[cmd.index("--bundle") + 1] == "b"


def test_workbench_names_every_missing_dependency(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `[workbench]` install must say what else it needs, not crash on an import."""
    gone = {"numpy", "torch"}
    real = importlib.util.find_spec
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name, *a: None if name in gone else real(name, *a),
    )
    assert cli.main(["workbench", "--no-open"]) == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "missing numpy, torch" in err
    assert "formamech[verify,workbench]" in err
