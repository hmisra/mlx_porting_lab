import os
from typing import Any

from mlx_porting_lab.adapters.base import ModelPortAdapter, SourceInspection, ValidationReport
from mlx_porting_lab.conversion.manifest import PortManifest


class HFMLXLMAdapter(ModelPortAdapter):
    name = "hf_mlx_lm"

    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        return SourceInspection(num_source_tensors=0, keys=[])

    def build_target_model(self, manifest: PortManifest) -> Any:
        return None

    def load_source_weights(self, manifest: PortManifest) -> dict[str, Any]:
        return {}

    def convert_weights(
        self,
        source_weights: dict[str, Any],
        manifest: PortManifest,
        inspection: SourceInspection,
    ) -> dict[str, Any]:

        # We delegate to mlx_lm.convert CLI
        try:
            import subprocess

            repo = manifest.source.hf_repo
            if not repo:
                raise ValueError("hf_repo must be provided for hf_mlx_lm adapter")

            print(f"Delegating conversion to mlx_lm for {repo}")

            cmd = [
                "python",
                "-m",
                "mlx_lm",
                "convert",
                "--hf-path",
                repo,
            ]

            if manifest.target.output_dir:
                # Remove if exists because mlx_lm.convert fails
                import shutil

                if os.path.exists(manifest.target.output_dir):
                    shutil.rmtree(manifest.target.output_dir)
                cmd.extend(["--mlx-path", manifest.target.output_dir])

            if manifest.target.quantization:
                cmd.extend(["-q", "--q-bits", manifest.target.quantization.replace("q", "")])

            subprocess.run(cmd, check=True)

        except ImportError:
            print("mlx-lm not installed or MLX unavailable.")
        except subprocess.CalledProcessError as e:
            print(f"Conversion failed: {e}")

        return {}

    def load_target_weights(
        self, model: Any, converted_weights: dict[str, Any], strict: bool
    ) -> None:
        pass

    def validate(
        self, manifest: PortManifest, model: Any, converted_weights: dict[str, Any]
    ) -> ValidationReport:
        # Check if files exist
        passed = os.path.exists(os.path.join(manifest.target.output_dir, "config.json"))
        return ValidationReport(passed=passed, details={"mlx_lm_convert": passed})
