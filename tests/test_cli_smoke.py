import subprocess
import sys
from pathlib import Path


def test_cli_smoke():
    manifest_path = Path("examples/manifests/synthetic_tiny.yaml")
    assert manifest_path.exists()

    cmd = [sys.executable, "-m", "mlx_porting_lab.cli", "inspect", "--manifest", str(manifest_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")

    assert result.returncode == 0
    assert "Inspection complete" in result.stdout


def test_cli_unknown_adapter_errors():
    # Create a temp manifest with bad adapter
    import os
    import tempfile

    import yaml

    bad_manifest = {
        "model_id": "bad",
        "adapter": "nonexistent_adapter_xyz",
        "source": {"local": True},
        "target": {"output_dir": "/tmp/does_not_matter"},
        "validation": {},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(bad_manifest, f)
        tmp_path = f.name
    try:
        cmd = [sys.executable, "-m", "mlx_porting_lab.cli", "inspect", "--manifest", tmp_path]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
        assert result.returncode != 0
        assert "Unknown adapter" in (result.stdout + result.stderr)
    finally:
        os.unlink(tmp_path)
