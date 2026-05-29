from pathlib import Path

import yaml

from mlx_porting_lab.conversion.manifest import PortManifest


def test_personaplex_manifest():
    manifest_path = Path("examples/manifests/personaplex_7b_v1.yaml")
    with open(manifest_path) as f:
        data = yaml.safe_load(f)

    manifest = PortManifest(**data)
    assert manifest.adapter == "personaplex"
    assert manifest.source.hf_repo == "nvidia/personaplex-7b-v1"
    assert manifest.validation.smoke.optional is True
