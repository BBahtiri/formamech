"""Hyperelastic material models beyond the closed-form Neo-Hookean (S25).

A model is a strain-energy formula (:mod:`piginot.contracts.energy_formula`):
a built-in one (Mooney-Rivlin, Yeoh, Gent) or a user's, registered by its
content name. :mod:`piginot.physics` dispatches every such model here; the
admission gate (:mod:`piginot.materials.admission`) decides whether a model
may be trained.
"""

from piginot.materials.artifact import (
    MATERIAL_ARTIFACT_SCHEMA,
    MaterialArtifactKind,
    MaterialArtifactRef,
    ensure_material_registered,
    export_material_artifact,
    load_material_artifact,
)
from piginot.materials.hyperelastic import (
    FormulaMaterial,
    embed,
    invariants,
    material_values,
    torch_value,
)
from piginot.materials.neural_polyconvex import (
    NEURAL_PANN_PREFIX,
    NEURAL_PANN_SCHEMA,
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    deserialize_neural_material_bytes,
    load_neural_material,
    save_neural_material,
    serialize_neural_material_bytes,
)
from piginot.materials.registry import (
    formula_for,
    is_formula_model,
    is_neural_model,
    is_registered_model,
    known_models,
    neural_material_for,
    register,
    register_neural_material,
    resolve,
)

__all__ = (
    "MATERIAL_ARTIFACT_SCHEMA",
    "NEURAL_PANN_PREFIX",
    "NEURAL_PANN_SCHEMA",
    "FormulaMaterial",
    "MaterialArtifactKind",
    "MaterialArtifactRef",
    "PolyconvexNeuralConfig",
    "PolyconvexNeuralMaterial",
    "deserialize_neural_material_bytes",
    "embed",
    "ensure_material_registered",
    "export_material_artifact",
    "formula_for",
    "invariants",
    "is_formula_model",
    "is_neural_model",
    "is_registered_model",
    "known_models",
    "load_material_artifact",
    "load_neural_material",
    "material_values",
    "neural_material_for",
    "register",
    "register_neural_material",
    "resolve",
    "save_neural_material",
    "serialize_neural_material_bytes",
    "torch_value",
)
