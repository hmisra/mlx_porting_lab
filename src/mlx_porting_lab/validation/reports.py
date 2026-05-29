import json
import os
from typing import Any

from mlx_porting_lab.adapters.base import SourceInspection, ValidationReport
from mlx_porting_lab.conversion.manifest import PortManifest


def write_conversion_report(
    manifest: PortManifest,
    inspection: SourceInspection,
    validation: ValidationReport,
    env_info: dict[str, Any],
):
    report_dict = {
        "model_id": manifest.model_id,
        "adapter": manifest.adapter,
        "source": manifest.source.model_dump(),
        "target": manifest.target.model_dump(),
        "environment": env_info,
        "inspection": {
            "num_source_tensors": inspection.num_source_tensors,
            "keys_inspected": len(inspection.keys),
        },
        "validation": {"strict_load": manifest.validation.strict_load, **validation.details},
        "artifacts": {"output_dir": manifest.target.output_dir},
    }

    os.makedirs(manifest.target.output_dir, exist_ok=True)
    json_path = os.path.join(manifest.target.output_dir, "conversion_report.json")
    md_path = os.path.join(manifest.target.output_dir, "conversion_report.md")

    with open(json_path, "w") as f:
        json.dump(report_dict, f, indent=2)

    # Write Markdown
    md = f"# Conversion Report: {manifest.model_id}\n\n"
    md += f"- **Adapter**: {manifest.adapter}\n"
    md += f"- **Target**: {manifest.target.output_dir}\n"
    md += f"- **Passed**: {'Yes' if validation.passed else 'No'}\n\n"

    md += "## Validation\n"
    for k, v in validation.details.items():
        md += f"### {k}\n```json\n{json.dumps(v, indent=2)}\n```\n"

    with open(md_path, "w") as f:
        f.write(md)
