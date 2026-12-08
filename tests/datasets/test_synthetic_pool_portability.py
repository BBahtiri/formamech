"""The synthetic generator's worker pool must work without ``fork`` (Windows)."""

from __future__ import annotations

import multiprocessing as mp

import pytest

from piginot.datasets import constitutive_synthetic as cs


def _read_ctx(_: int) -> object:
    return cs._CTX.get("marker")


def test_pool_context_falls_back_to_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mp, "get_all_start_methods", lambda: ["spawn"])
    assert cs._pool_context().get_start_method() == "spawn"


def test_spawned_workers_receive_the_shared_context() -> None:
    ctx = mp.get_context("spawn")
    with ctx.Pool(2, initializer=cs._init_worker, initargs=({"marker": "ok"},)) as pool:
        assert pool.map(_read_ctx, [0, 1]) == ["ok", "ok"]
