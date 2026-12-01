"""Self-contained, tamper-checked constitutive MaterialArtifact contracts.

Provides a unified persistence and cross-process registration layer for
constitutive artifacts across FormaMech workspaces, 2D/3D surrogate bundles,
the AI-agent harness, and CLI tools:

* :attr:`MaterialArtifactKind.FORMULA` — analytical or user strain-energy formula
* :attr:`MaterialArtifactKind.NEURAL_PANN` — finite-strain
  :class:`~piginot.materials.neural_polyconvex.PolyconvexNeuralMaterial`
* :attr:`MaterialArtifactKind.STATEFUL_NEURAL` — forward-compatible schema slot
  for path-dependent thermodynamically consistent neural constitutive models
  (``piginot.stateful``)

Package isolation: pure Python stdlib + PyTorch + ``safetensors`` +
:mod:`piginot.contracts` / :mod:`piginot.materials` (zero SciPy, FEM, mesh, or
SymPy imports, preserving S25 anti-scope invariants).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from piginot.contracts import MaterialSpec, canonical_json_bytes
from piginot.materials.neural_polyconvex import (
    NEURAL_PANN_PREFIX,
    PolyconvexNeuralMaterial,
    load_neural_material,
    save_neural_material,
)
from piginot.materials.registry import register_neural_material

MATERIAL_ARTIFACT_SCHEMA: Final = "formamech.material-artifact-v1"


class MaterialArtifactKind(StrEnum):
    """Canonical constitutive artifact kinds supported across FormaMech."""

    FORMULA = "formula"
    NEURAL_PANN = "neural_pann"
    STATEFUL_NEURAL = "stateful_neural"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class MaterialArtifactRef:
    """Immutable, self-hashed reference to a persisted constitutive artifact."""

    kind: MaterialArtifactKind
    model_name: str
    material_name: str
    weights_relpath: str | None = None
    weights_sha256: str | None = None
    content_hash: str | None = None
    admission_passed: bool | None = None
    admission_sha256: str | None = None
    metadata: Mapping[str, Any] = ()  # type: ignore[assignment]
    schema: str = MATERIAL_ARTIFACT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MATERIAL_ARTIFACT_SCHEMA:
            raise ValueError(
                f"unexpected material artifact schema {self.schema!r}; "
                f"expected {MATERIAL_ARTIFACT_SCHEMA!r}"
            )
        if not isinstance(self.kind, MaterialArtifactKind):
            object.__setattr__(self, "kind", MaterialArtifactKind(str(self.kind)))
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(self.material_name, str) or not self.material_name.strip():
            raise ValueError("material_name must be a non-empty string")
        if self.kind is MaterialArtifactKind.NEURAL_PANN and not (
            self.model_name.startswith(NEURAL_PANN_PREFIX)
        ):
            raise ValueError(
                f"NEURAL_PANN model_name must start with {NEURAL_PANN_PREFIX!r}, "
                f"got {self.model_name!r}"
            )
        meta = dict(self.metadata) if isinstance(self.metadata, Mapping) else {}
        object.__setattr__(self, "metadata", meta)

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": self.kind.value,
            "model_name": self.model_name,
            "material_name": self.material_name,
            "weights_relpath": self.weights_relpath,
            "weights_sha256": self.weights_sha256,
            "content_hash": self.content_hash,
            "admission_passed": self.admission_passed,
            "admission_sha256": self.admission_sha256,
            "metadata": dict(self.metadata),
        }

    @property
    def manifest_sha256(self) -> str:
        return _sha256_bytes(canonical_json_bytes(self.document()))

    def to_manifest_document(self) -> dict[str, Any]:
        return {**self.document(), "manifest_sha256": self.manifest_sha256}

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> MaterialArtifactRef:
        if not isinstance(doc, Mapping):
            raise TypeError("material artifact document must be a mapping")
        recorded_sha = doc.get("manifest_sha256")
        ref = cls(
            schema=str(doc.get("schema", MATERIAL_ARTIFACT_SCHEMA)),
            kind=MaterialArtifactKind(str(doc["kind"])),
            model_name=str(doc["model_name"]),
            material_name=str(doc.get("material_name", doc["model_name"])),
            weights_relpath=(
                None
                if doc.get("weights_relpath") is None
                else str(doc["weights_relpath"])
            ),
            weights_sha256=(
                None
                if doc.get("weights_sha256") is None
                else str(doc["weights_sha256"])
            ),
            content_hash=(
                None if doc.get("content_hash") is None else str(doc["content_hash"])
            ),
            admission_passed=(
                None
                if doc.get("admission_passed") is None
                else bool(doc["admission_passed"])
            ),
            admission_sha256=(
                None
                if doc.get("admission_sha256") is None
                else str(doc["admission_sha256"])
            ),
            metadata=dict(doc.get("metadata", {}))
            if isinstance(doc.get("metadata"), Mapping)
            else {},
        )
        if recorded_sha is not None and str(recorded_sha) != ref.manifest_sha256:
            raise ValueError(
                "material artifact manifest_sha256 mismatch: artifact may be tampered"
            )
        return ref


def export_material_artifact(
    material: PolyconvexNeuralMaterial,
    weights_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
    base_dir: Path | str | None = None,
    material_name: str | None = None,
    admission_passed: bool | None = None,
    admission_sha256: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> MaterialArtifactRef:
    """Persist a PANN to tamper-checked ``safetensors`` and optional JSON manifest."""
    if not isinstance(material, PolyconvexNeuralMaterial):
        raise TypeError("material must be a PolyconvexNeuralMaterial")
    w_path = Path(weights_path).resolve()
    saved = save_neural_material(material, w_path)
    register_neural_material(material)

    if base_dir is not None:
        relpath = w_path.relative_to(Path(base_dir).resolve()).as_posix()
    elif manifest_path is not None:
        relpath = w_path.relative_to(Path(manifest_path).resolve().parent).as_posix()
    else:
        relpath = w_path.name

    ref = MaterialArtifactRef(
        kind=MaterialArtifactKind.NEURAL_PANN,
        model_name=material.model_name,
        material_name=material_name or material.model_name,
        weights_relpath=relpath,
        weights_sha256=str(saved["file_sha256"]),
        content_hash=material.content_hash,
        admission_passed=admission_passed,
        admission_sha256=admission_sha256,
        metadata={} if metadata is None else dict(metadata),
    )
    if manifest_path is not None:
        m_path = Path(manifest_path).resolve()
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_bytes(canonical_json_bytes(ref.to_manifest_document()) + b"\n")
    return ref


def ensure_material_registered(
    ref: MaterialArtifactRef,
    base_dir: Path | str,
) -> MaterialSpec:
    """Verify artifact digest on disk, register into ``_NEURAL``, and return ``MaterialSpec``."""
    if ref.kind is MaterialArtifactKind.NEURAL_PANN:
        if not ref.weights_relpath:
            raise ValueError("NEURAL_PANN artifact ref is missing weights_relpath")
        w_path = (Path(base_dir).resolve() / ref.weights_relpath).resolve()
        if not w_path.is_file():
            raise FileNotFoundError(f"neural material weights not found: {w_path}")
        raw = w_path.read_bytes()
        if ref.weights_sha256 is not None:
            actual = _sha256_bytes(raw)
            if actual != ref.weights_sha256:
                raise ValueError(
                    f"material artifact weights SHA-256 mismatch: expected "
                    f"{ref.weights_sha256}, computed {actual}"
                )
        mat = load_neural_material(w_path)
        if mat.model_name != ref.model_name:
            raise ValueError(
                f"material artifact model_name mismatch: manifest has "
                f"{ref.model_name!r}, weights have {mat.model_name!r}"
            )
        if ref.content_hash is not None and mat.content_hash != ref.content_hash:
            raise ValueError("material artifact content_hash mismatch")
        register_neural_material(mat)
        return mat.to_material_spec(ref.material_name)
    if ref.kind is MaterialArtifactKind.STATEFUL_NEURAL:
        raise NotImplementedError(
            "STATEFUL_NEURAL material artifacts require piginot.stateful constitutive loader"
        )
    raise ValueError(
        f"ensure_material_registered does not load analytical kind {ref.kind.value!r}"
    )


def load_material_artifact(
    path: Path | str,
    *,
    material_name: str | None = None,
) -> tuple[MaterialSpec, MaterialArtifactRef]:
    """Load, verify, and register a PANN from either ``.safetensors`` or JSON manifest."""
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"material artifact not found: {src}")
    if src.suffix.lower() == ".json":
        doc = json.loads(src.read_text(encoding="utf-8"))
        ref = MaterialArtifactRef.from_document(doc)
        spec = ensure_material_registered(ref, src.parent)
        if material_name is not None and spec.name != material_name:
            spec = MaterialSpec(
                name=material_name,
                model=spec.model,
                properties=spec.properties,
            )
        return spec, ref

    raw = src.read_bytes()
    mat = load_neural_material(src)
    register_neural_material(mat)
    name = material_name or mat.model_name
    ref = MaterialArtifactRef(
        kind=MaterialArtifactKind.NEURAL_PANN,
        model_name=mat.model_name,
        material_name=name,
        weights_relpath=src.name,
        weights_sha256=_sha256_bytes(raw),
        content_hash=mat.content_hash,
    )
    return mat.to_material_spec(name), ref


__all__ = (
    "MATERIAL_ARTIFACT_SCHEMA",
    "MaterialArtifactKind",
    "MaterialArtifactRef",
    "ensure_material_registered",
    "export_material_artifact",
    "load_material_artifact",
)
