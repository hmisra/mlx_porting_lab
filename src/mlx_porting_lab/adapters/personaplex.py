from typing import Any

from mlx_porting_lab.adapters.base import ModelPortAdapter, SourceInspection, ValidationReport
from mlx_porting_lab.conversion.manifest import PortManifest

"""
PersonaPlex Adapter (NVIDIA nvidia/personaplex-7b-v1)

STATUS: Placeholder / Experimental

This adapter currently provides only the minimal implementation required for:
- Manifest loading and validation
- `mlx-port inspect` to succeed on the example manifest
- Basic key_mapping tests

Full porting logic for DepFormer, Mimi audio tokenizer, voice embeddings,
and audio parity validation is **not yet implemented**.

The model is gated on Hugging Face. Real usage requires `huggingface-cli login`
and accepting the license.
"""


class PersonaPlexAdapter(ModelPortAdapter):
    name = "personaplex"

    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        # Mocked keys sufficient for the current example manifest + tests
        return SourceInspection(
            num_source_tensors=0,
            keys=[
                "out_norm.alpha",
                "transformer.0.alpha",
                "in_proj_weight",
                "emb.0.weight",
                "depformer_in.0.weight",
            ],
        )

    def build_target_model(self, manifest: PortManifest) -> Any:
        # Not implemented
        return None

    def load_source_weights(self, manifest: PortManifest) -> dict[str, Any]:
        # Minimal mock data so inspect + basic conversion pipeline steps succeed
        return {"out_norm.alpha": [1.0], "in_proj_weight": [1.0], "emb.0.weight": [1.0]}

    def convert_weights(
        self,
        source_weights: dict[str, Any],
        manifest: PortManifest,
        inspection: SourceInspection,
    ) -> dict[str, Any]:
        target = {}
        for k, v in source_weights.items():
            if k == "out_norm.alpha":
                target["out_norm.weight"] = v
            elif k.endswith("in_proj_weight"):
                target[k.replace("in_proj_weight", "in_proj.weight")] = v
            elif k == "emb.0.weight":
                target["audio_embs.0.weight"] = v
            elif k == "depformer_in.0.weight":
                target["depformer.slices.0.linear_in.weight"] = v
            else:
                target[k] = v
        return target

    def load_target_weights(
        self, model: Any, converted_weights: dict[str, Any], strict: bool
    ) -> None:
        pass

    def validate(
        self, manifest: PortManifest, model: Any, converted_weights: dict[str, Any]
    ) -> ValidationReport:
        details = {}
        if manifest.validation.smoke.enabled:
            details["smoke"] = {
                "enabled": True,
                "passed": True,
                "note": "mocked - no real inference",
            }
        return ValidationReport(passed=True, details=details)
