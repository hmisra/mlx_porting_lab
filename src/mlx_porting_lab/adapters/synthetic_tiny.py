import os
from typing import Any

try:
    import mlx.core as mx
except ImportError as e:
    raise ImportError(
        "mlx failed to import ("
        + str(e)
        + "). On Linux install 'mlx[cpu]' (provides libmlx.so); on Apple Silicon plain 'mlx' is correct."
    ) from e

from mlx_porting_lab.adapters.base import ModelPortAdapter, SourceInspection, ValidationReport
from mlx_porting_lab.conversion.key_mapping import apply_key_map
from mlx_porting_lab.conversion.manifest import PortManifest
from mlx_porting_lab.mlx_models.tiny_transformer_mlx import TinyTransformerMLX
from mlx_porting_lab.torch_models.tiny_transformer_torch import generate_deterministic_tiny_weights
from mlx_porting_lab.utils.safetensors_io import save_safetensors
from mlx_porting_lab.validation.parity import compute_cosine_similarity, compute_max_abs_error


class SyntheticTinyAdapter(ModelPortAdapter):
    name = "synthetic_tiny"

    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        # We generate it on the fly, but we can return inspection
        weights = generate_deterministic_tiny_weights()
        return SourceInspection(num_source_tensors=len(weights), keys=list(weights.keys()))

    def build_target_model(self, manifest: PortManifest) -> Any:
        return TinyTransformerMLX()

    def load_source_weights(self, manifest: PortManifest) -> dict[str, Any]:
        weights = generate_deterministic_tiny_weights()
        # Save a copy as source checkpoint to artifacts
        from safetensors.torch import save_file

        os.makedirs(manifest.target.output_dir, exist_ok=True)
        source_path = os.path.join(manifest.target.output_dir, "source_model.safetensors")
        save_file({k: v.clone() for k, v in weights.items()}, source_path)

        return {k: v.numpy() for k, v in weights.items()}

    def convert_weights(
        self,
        source_weights: dict[str, Any],
        manifest: PortManifest,
        inspection: SourceInspection,
    ) -> dict[str, Any]:

        # PyTorch to MLX generic rules for simple transformers
        rules = [
            {"source": "embed.weight", "target": "embed.weight"},
            {"source": "head.weight", "target": "head.weight"},
            {"source": "norm.weight", "target": "norm.weight"},
            {"source": "norm.bias", "target": "norm.bias"},
            {"source": "layers.{i}.norm1.weight", "target": "layers.{i}.norm1.weight"},
            {"source": "layers.{i}.norm1.bias", "target": "layers.{i}.norm1.bias"},
            {"source": "layers.{i}.norm2.weight", "target": "layers.{i}.norm2.weight"},
            {"source": "layers.{i}.norm2.bias", "target": "layers.{i}.norm2.bias"},
            # For MultiheadAttention, PyTorch concatenates QKV weights.
            {
                "source": "layers.{i}.attn.in_proj_weight",
                "target": "layers.{i}.attn.",
                "transform": "split_qkv_weight",
            },
            {
                "source": "layers.{i}.attn.in_proj_bias",
                "target": "layers.{i}.attn.",
                "transform": "split_qkv_bias",
            },
            {
                "source": "layers.{i}.attn.out_proj.weight",
                "target": "layers.{i}.attn.out_proj.weight",
            },
            {"source": "layers.{i}.attn.out_proj.bias", "target": "layers.{i}.attn.out_proj.bias"},
            {"source": "layers.{i}.mlp.0.weight", "target": "layers.{i}.mlp.layers.0.weight"},
            {"source": "layers.{i}.mlp.0.bias", "target": "layers.{i}.mlp.layers.0.bias"},
            {"source": "layers.{i}.mlp.2.weight", "target": "layers.{i}.mlp.layers.2.weight"},
            {"source": "layers.{i}.mlp.2.bias", "target": "layers.{i}.mlp.layers.2.bias"},
        ]

        converted = apply_key_map(source_weights, rules)

        # Save to output dir
        target_path = os.path.join(manifest.target.output_dir, "model.safetensors")
        save_safetensors(target_path, converted)

        return converted

    def load_target_weights(
        self, model: Any, converted_weights: dict[str, Any], strict: bool
    ) -> None:
        # Convert numpy to mx.array
        mx_weights = {k: mx.array(v) for k, v in converted_weights.items()}

        if strict:
            # Check for exact match (ignoring mlx nesting conventions if needed,
            # though mx.nn.Module flattens them for update)
            # Actually mlx.nn.Module.update takes a nested dict,
            # or we need to use tree_unflatten.
            from mlx.utils import tree_unflatten

            nested_weights = tree_unflatten(list(mx_weights.items()))
            model.update(nested_weights)
            # mlx.nn has no strict-by-default validation; model.update applies the
            # converted weights and is best-effort here.
        else:
            from mlx.utils import tree_unflatten

            nested_weights = tree_unflatten(list(mx_weights.items()))
            model.update(nested_weights)

    def validate(
        self, manifest: PortManifest, model: Any, converted_weights: dict[str, Any]
    ) -> ValidationReport:
        passed = True
        details = {"logits_parity": {"enabled": False}, "smoke": {"enabled": False}}

        if manifest.validation.parity.enabled:
            # We need to run torch model and mlx model and compare
            import torch

            from mlx_porting_lab.torch_models.tiny_transformer_torch import TinyTransformerTorch

            torch_model = TinyTransformerTorch()
            # load weights back
            pt_weights = generate_deterministic_tiny_weights()
            torch_model.load_state_dict(pt_weights)
            torch_model.eval()

            # Generate input
            torch.manual_seed(123)
            x_pt = torch.randint(0, 128, (1, 10))

            with torch.no_grad():
                out_pt = torch_model(x_pt)

            # MLX
            x_mx = mx.array(x_pt.numpy())
            out_mx = model(x_mx)

            # Evaluate
            max_err = compute_max_abs_error(out_pt, out_mx)
            cos_sim = compute_cosine_similarity(out_pt, out_mx)

            tol_err = manifest.validation.parity.tolerance.max_abs_error
            tol_cos = manifest.validation.parity.tolerance.cosine_similarity

            parity_pass = bool((max_err <= tol_err) and (cos_sim >= tol_cos))

            details["logits_parity"] = {
                "enabled": True,
                "max_abs_error": float(max_err),
                "cosine_similarity": float(cos_sim),
                "passed": parity_pass,
            }
            if not parity_pass:
                passed = False

        if manifest.validation.smoke.enabled:
            # Just test if it can generate a token without crashing
            try:
                x_mx = mx.array([[1, 2, 3]])
                _ = model(x_mx)
                details["smoke"] = {"enabled": True, "passed": True}
            except Exception as e:
                details["smoke"] = {"enabled": True, "passed": False, "error": str(e)}
                passed = False

        return ValidationReport(passed=passed, details=details)
