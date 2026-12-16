"""A missing package or system library is reported as such, with the install step, not as bad input."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from piginot.harness.session import _error_recovery, _missing_dependency
from piginot.workbench_api import doctor


def _chained(outer: Exception, cause: BaseException) -> Exception:
    try:
        raise outer from cause
    except Exception as exc:  # noqa: BLE001 - building a chained exception for the test
        return exc


def test_a_missing_python_package_names_the_extra_to_install() -> None:
    exc = ModuleNotFoundError("No module named 'safetensors'", name="safetensors")
    code, hint, nxt = _error_recovery(exc)
    assert code == "MISSING_DEPENDENCY"
    assert "pip install 'formamech[ml]'" in hint
    assert "not a problem with the arguments" in hint
    assert nxt == ("discover.backends",)


def test_a_missing_system_library_behind_a_wrapped_error_is_found() -> None:
    lib = OSError(
        "libGLU.so.1: cannot open shared object file: No such file or directory"
    )
    exc = _chained(ValueError("meshing failed"), lib)
    code, hint, _ = _error_recovery(exc)
    assert code == "MISSING_DEPENDENCY"
    assert "libGLU.so.1" in hint and "apt install libglu1-mesa" in hint


def test_an_ordinary_value_error_is_not_a_dependency_problem() -> None:
    assert _missing_dependency(ValueError("thickness must be positive")) is None
    code, _, _ = _error_recovery(ValueError("thickness must be positive"))
    assert code != "MISSING_DEPENDENCY"


def test_an_unrelated_context_does_not_make_an_error_a_dependency_problem() -> None:
    # Only explicit causes count: an ImportError that was merely being handled is not the reason.
    try:
        try:
            raise ImportError("optional speedup missing")
        except ImportError:
            raise ValueError("bad bounds")  # noqa: B904 - implicit context on purpose
    except ValueError as exc:
        assert _missing_dependency(exc) is None


def test_preflight_reports_a_package_that_is_installed_but_cannot_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "fm_broken_dependency"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "raise OSError('libGLU.so.1: cannot open shared object file')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "fm_broken_dependency", raising=False)
    present, detail = doctor._probe("fm_broken_dependency")
    assert present is False
    assert detail is not None and "cannot load" in detail and "libGLU" in detail
    assert doctor._probe("json") == (True, None)
    assert doctor._probe("fm_no_such_module_anywhere") == (False, None)


def test_preflight_lists_safetensors_with_its_install_command() -> None:
    spec = next(c for c in doctor._CHECKS if c["id"] == "safetensors")
    assert "formamech[ml]" in spec["fix"]
    report = doctor.run_checks()
    assert "safetensors" in {c["id"] for c in report["checks"]}
    assert all("detail" in c for c in report["checks"])
