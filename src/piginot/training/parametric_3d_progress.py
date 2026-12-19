"""Resumable training of parametric 3D surrogates within a per-call time limit.

A harness call has a wall-time limit (``HarnessBudget.max_call_wall_time_s``). One
FEM anchor solve or one training epoch on a laptop can take seconds, so a retrain
with many designs may not fit in one call. :class:`TrainingControl` lets
:func:`~piginot.training.parametric_3d_engine.train_parametric_3d_operator` stop
before the deadline instead of being cut off: every FEM anchor it solved is kept,
the epochs it ran are saved in a checkpoint, and it raises
:class:`TrainingStoppedAtTimeLimit`. The next call with the same arguments finds
that progress (bound by a hash of everything that defines the run), does not solve
an anchor twice and continues at the next epoch, so the bundle it saves is the one
an uninterrupted run would have saved. Only the work that ran is charged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from safetensors.torch import load_file, save_file

from piginot.contracts import canonical_json_bytes

TRAINING_PROGRESS_SCHEMA: Final = "formamech.parametric-3d-training-progress-v1"
_CHECKPOINT_META: Final = "checkpoint.json"
_CHECKPOINT_TENSORS: Final = "checkpoint.safetensors"


class TrainingStoppedAtTimeLimit(RuntimeError):
    """Training stopped before the call's time limit; calling again continues.

    ``progress`` says how far it got: ``anchors_done`` of ``anchors_total`` FEM
    anchors and ``epochs_done`` of ``epochs_total`` epochs.
    """

    def __init__(self, message: str, progress: Mapping[str, int]) -> None:
        super().__init__(message)
        self.progress = dict(progress)


def binding_hash(document: Mapping[str, Any]) -> str:
    """SHA-256 of everything that defines a training run (canonical JSON)."""
    body = {"schema": TRAINING_PROGRESS_SCHEMA, **dict(document)}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def array_digest(*arrays: ArrayLike) -> str:
    """SHA-256 over the dtype, shape and bytes of the arrays, in order."""
    h = hashlib.sha256()
    for a in arrays:
        c = np.ascontiguousarray(a)
        h.update(str(c.dtype).encode())
        h.update(repr(c.shape).encode())
        h.update(c.tobytes())
    return h.hexdigest()


@dataclass(slots=True)
class TrainingProgressStore:
    """FEM anchors and an epoch checkpoint of one run, in ``root/<binding>``.

    Everything is written as safetensors (tensors) and JSON (the rest), never as
    executable serialization, and the checkpoint names the run it belongs to.
    """

    root: Path
    binding: str

    @property
    def directory(self) -> Path:
        return self.root / self.binding[:32]

    def anchor(self, key: str) -> NDArray[np.float64] | None:
        path = self.directory / f"anchor-{key}.safetensors"
        if not path.is_file():
            return None
        values = load_file(str(path))["u"]
        return np.asarray(values.numpy(), dtype=np.float64)

    def save_anchor(self, key: str, values: NDArray[Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64))
        _write_atomic(
            self.directory / f"anchor-{key}.safetensors",
            lambda tmp: save_file({"u": tensor}, str(tmp)),
        )

    def checkpoint(self) -> TrainingCheckpoint | None:
        """The saved epoch checkpoint of this run, or ``None``.

        Refused unless it names this run's binding.
        """
        meta_path = self.directory / _CHECKPOINT_META
        tensor_path = self.directory / _CHECKPOINT_TENSORS
        if not meta_path.is_file() or not tensor_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("binding") != self.binding:
            raise ValueError(
                "the saved training checkpoint belongs to another run; delete "
                f"{self.directory} to start over"
            )
        return TrainingCheckpoint(meta=meta, tensors=load_file(str(tensor_path)))

    def save_checkpoint(
        self, meta: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        flat = {k: v.detach().to(device="cpu").contiguous() for k, v in tensors.items()}
        _write_atomic(
            self.directory / _CHECKPOINT_TENSORS,
            lambda tmp: save_file(flat, str(tmp)),
        )
        body = {**dict(meta), "binding": self.binding}
        _write_atomic(
            self.directory / _CHECKPOINT_META,
            lambda tmp: tmp.write_text(json.dumps(body, sort_keys=True), "utf-8"),
        )

    def clear(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class TrainingCheckpoint:
    """A saved epoch checkpoint: JSON metadata and named tensors."""

    meta: dict[str, Any]
    tensors: dict[str, torch.Tensor]


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


def pack_state(
    prefix: str, state: Mapping[str, Any], tensors: dict[str, torch.Tensor]
) -> Any:
    """Move the tensors of a nested state dict into ``tensors``; return the rest.

    Each tensor is replaced by ``{"__tensor__": key}``, so the remainder is plain
    JSON and :func:`unpack_state` can rebuild the original structure.
    """

    def walk(path: str, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            tensors[path] = value
            return {"__tensor__": path}
        if isinstance(value, Mapping):
            return {
                "__map__": [
                    [_key_doc(k), walk(f"{path}.{k}", v)] for k, v in value.items()
                ]
            }
        if isinstance(value, tuple):
            return {"__tuple__": [walk(f"{path}.{i}", v) for i, v in enumerate(value)]}
        if isinstance(value, list):
            return [walk(f"{path}.{i}", v) for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            return {"__float__": repr(value)}
        return value

    return walk(prefix, state)


def unpack_state(doc: Any, tensors: Mapping[str, torch.Tensor]) -> Any:
    """Inverse of :func:`pack_state`."""
    if isinstance(doc, dict):
        if "__tensor__" in doc:
            return tensors[str(doc["__tensor__"])]
        if "__map__" in doc:
            return {_key_value(k): unpack_state(v, tensors) for k, v in doc["__map__"]}
        if "__tuple__" in doc:
            return tuple(unpack_state(v, tensors) for v in doc["__tuple__"])
        if "__float__" in doc:
            return float(doc["__float__"])
    if isinstance(doc, list):
        return [unpack_state(v, tensors) for v in doc]
    return doc


def _key_doc(key: Any) -> Any:
    # Optimizer state is keyed by parameter index (an int); keep the type.
    return {"__int__": key} if isinstance(key, int) else str(key)


def _key_value(doc: Any) -> Any:
    return int(doc["__int__"]) if isinstance(doc, dict) else str(doc)


@dataclass(slots=True)
class TrainingControl:
    """Deadline, charging and saved progress for one training call.

    ``deadline`` is a :func:`time.monotonic` time. ``charge_solve`` is called with
    1 before each FEM anchor that is actually solved (not one found in ``store``),
    and ``charge_epochs`` with 1 before each epoch that runs. Without a ``store``
    nothing is kept, so a deadline then only stops the run.
    """

    deadline: float | None = None
    charge_solve: Callable[[int], None] | None = None
    charge_epochs: Callable[[int], None] | None = None
    store_root: Path | None = None
    _store: TrainingProgressStore | None = field(default=None, init=False)
    _solve_seconds: list[float] = field(default_factory=list, init=False)
    _epoch_seconds: list[float] = field(default_factory=list, init=False)

    def bind(self, binding: str) -> TrainingProgressStore | None:
        if self.store_root is not None:
            self._store = TrainingProgressStore(Path(self.store_root), binding)
        return self._store

    @property
    def store(self) -> TrainingProgressStore | None:
        return self._store

    def _room(self, spent: list[float]) -> bool:
        if self.deadline is None:
            return True
        return time.monotonic() + max(spent, default=0.0) <= self.deadline

    def room_for_a_solve(self) -> bool:
        return self._room(self._solve_seconds)

    def room_for_an_epoch(self) -> bool:
        return self._room(self._epoch_seconds)

    def timed_solve(self, started: float) -> None:
        self._solve_seconds.append(time.monotonic() - started)

    def timed_epoch(self, started: float) -> None:
        self._epoch_seconds.append(time.monotonic() - started)


__all__ = (
    "TRAINING_PROGRESS_SCHEMA",
    "TrainingCheckpoint",
    "TrainingControl",
    "TrainingProgressStore",
    "TrainingStoppedAtTimeLimit",
    "array_digest",
    "binding_hash",
    "pack_state",
    "unpack_state",
)
