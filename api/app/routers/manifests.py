from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class ManifestPayload(BaseModel):
    content: dict[str, Any]


@router.post("/validate")
async def validate_manifest(payload: ManifestPayload):
    """Basic validation using the existing Pydantic model."""
    from mlx_porting_lab.conversion.manifest import PortManifest

    try:
        manifest = PortManifest(**payload.content)
        return {"valid": True, "model_id": manifest.model_id, "adapter": manifest.adapter}
    except Exception as e:
        return {"valid": False, "error": str(e)}


@router.get("/templates")
async def list_templates():
    """Return example manifests as templates."""
    templates = [
        {
            "name": "Standard HF Model",
            "adapter": "hf_mlx_lm",
            "file": "examples/manifests/qwen2_0_5b.yaml",
        },
        {
            "name": "HiDream-O1 Image",
            "adapter": "hidream",
            "file": "examples/manifests/hidream_o1_image.yaml",
        },
        {
            "name": "Synthetic Tiny (Reference)",
            "adapter": "synthetic_tiny",
            "file": "examples/manifests/synthetic_tiny.yaml",
        },
    ]
    return templates
