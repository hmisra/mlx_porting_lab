import argparse
import logging
from pathlib import Path

import yaml

from mlx_porting_lab.conversion.convert import run_conversion_pipeline
from mlx_porting_lab.conversion.manifest import PortManifest

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("mlx-port")


def load_manifest(manifest_path: str) -> PortManifest:
    with open(manifest_path) as f:
        data = yaml.safe_load(f)
    return PortManifest(**data)


def get_adapter(adapter_name: str):
    if adapter_name == "synthetic_tiny":
        from mlx_porting_lab.adapters.synthetic_tiny import SyntheticTinyAdapter

        return SyntheticTinyAdapter()
    elif adapter_name == "personaplex":
        from mlx_porting_lab.adapters.personaplex import PersonaPlexAdapter

        return PersonaPlexAdapter()
    elif adapter_name == "hf_mlx_lm":
        from mlx_porting_lab.adapters.hf_mlx_lm import HFMLXLMAdapter

        return HFMLXLMAdapter()
    elif adapter_name == "hidream":
        from mlx_porting_lab.adapters.hidream import HiDreamAdapter

        return HiDreamAdapter()
    else:
        raise ValueError(
            f"Unknown adapter: {adapter_name}. "
            f"Supported: synthetic_tiny, personaplex, hf_mlx_lm, hidream"
        )


def main():
    parser = argparse.ArgumentParser(prog="mlx-port")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # inspect
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--manifest", required=True)

    # convert
    convert_parser = subparsers.add_parser("convert")
    convert_parser.add_argument("--manifest", required=True)
    convert_parser.add_argument("--allow-gated", action="store_true")

    # validate
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--manifest", required=True)

    # convert-and-validate
    cav_parser = subparsers.add_parser("convert-and-validate")
    cav_parser.add_argument("--manifest", required=True)

    # report
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--artifact-dir", required=True)

    args = parser.parse_args()

    if args.command in ["inspect", "convert", "validate", "convert-and-validate"]:
        manifest = load_manifest(args.manifest)
        adapter = get_adapter(manifest.adapter)

        if args.command == "inspect":
            inspection = adapter.inspect_source(manifest)
            # Keep as print for stable CLI output + existing tests/docs
            print(
                f"Inspection complete: {inspection.num_source_tensors} tensors, keys: {inspection.keys[:5]}..."
            )

        elif args.command == "convert":
            # Skip MLX model build + validation entirely (no mutation of caller's manifest)
            run_conversion_pipeline(manifest, adapter, skip_mlx_runtime=True)

        elif args.command == "convert-and-validate":
            run_conversion_pipeline(manifest, adapter)

    elif args.command == "report":
        p = Path(args.artifact_dir) / "conversion_report.json"
        if p.exists():
            print(p.read_text())
        else:
            logger.error("No report found.")


if __name__ == "__main__":
    main()
