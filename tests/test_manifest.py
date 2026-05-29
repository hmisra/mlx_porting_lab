from pathlib import Path

import yaml

from mlx_porting_lab.conversion.manifest import PortManifest


def test_all_manifests_load():
    manifests_dir = Path("examples/manifests")
    for manifest_path in manifests_dir.glob("*.yaml"):
        with open(manifest_path) as f:
            data = yaml.safe_load(f)
        manifest = PortManifest(**data)
        assert manifest.model_id is not None
        assert manifest.adapter is not None
