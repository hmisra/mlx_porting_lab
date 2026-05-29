import pytest

from mlx_porting_lab.adapters.synthetic_tiny import SyntheticTinyAdapter
from mlx_porting_lab.conversion.manifest import (
    PortManifest,
    SourceConfig,
    TargetConfig,
    ValidationConfig,
)
from mlx_porting_lab.utils.env import is_mlx_available


@pytest.fixture
def manifest(tmp_path):
    return PortManifest(
        model_id="test_tiny",
        adapter="synthetic_tiny",
        source=SourceConfig(local=True),
        target=TargetConfig(output_dir=str(tmp_path)),
        validation=ValidationConfig(),
    )


def test_synthetic_tiny_conversion(manifest):
    if not is_mlx_available():
        pytest.skip("MLX not available on this platform")

    adapter = SyntheticTinyAdapter()

    # 1. Inspect
    inspection = adapter.inspect_source(manifest)
    assert inspection.num_source_tensors > 0

    # 2. Build target
    model = adapter.build_target_model(manifest)
    assert model is not None

    # 3. Load Source
    source_weights = adapter.load_source_weights(manifest)
    assert len(source_weights) > 0

    # 4. Convert
    converted = adapter.convert_weights(source_weights, manifest, inspection)
    assert len(converted) > 0

    # 5. Load Target
    adapter.load_target_weights(model, converted, strict=True)

    # 6. Validate
    manifest.validation.parity.enabled = True
    report = adapter.validate(manifest, model, converted)
    assert report.passed is True
    assert report.details["logits_parity"]["passed"] is True
