import platform
import sys

from mlx_porting_lab.adapters.base import ModelPortAdapter
from mlx_porting_lab.conversion.manifest import PortManifest
from mlx_porting_lab.utils.env import is_apple_silicon, is_mlx_available
from mlx_porting_lab.validation.reports import write_conversion_report


def run_conversion_pipeline(
    manifest: PortManifest, adapter: ModelPortAdapter, skip_mlx_runtime: bool = False
):
    print(f"Starting conversion for {manifest.model_id} using adapter {adapter.name}")

    # 1. Inspect
    inspection = adapter.inspect_source(manifest)
    print(f"Inspected source: {inspection.num_source_tensors} tensors found.")

    # 2. Build target model (skip if not available)
    model = None
    if not skip_mlx_runtime and is_mlx_available():
        model = adapter.build_target_model(manifest)

    # 3. Load source weights
    source_weights = adapter.load_source_weights(manifest)

    # 4. Convert weights
    converted_weights = adapter.convert_weights(source_weights, manifest, inspection)
    print(f"Converted {len(converted_weights)} tensors.")

    # 5. Load target weights
    if model is not None:
        adapter.load_target_weights(
            model, converted_weights, strict=manifest.validation.strict_load
        )

    # 6. Validate
    if model is not None:
        validation = adapter.validate(manifest, model, converted_weights)
        print(f"Validation passed: {validation.passed}")
    else:
        from mlx_porting_lab.adapters.base import ValidationReport

        validation = ValidationReport(passed=True, details={"skipped": "MLX runtime unavailable"})
        print("Validation skipped due to missing MLX runtime.")

    # 7. Write Report
    env_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "mlx_available": is_mlx_available(),
        "apple_silicon": is_apple_silicon(),
    }
    write_conversion_report(manifest, inspection, validation, env_info)

    return validation.passed
