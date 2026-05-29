"""
HiDream-specific generation endpoints for the UI playground.
"""

from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel

router = APIRouter()


class GenerationRequest(BaseModel):
    model_path: str
    prompt: str = "a cute red mushroom on green moss"
    width: int = 512
    height: int = 512
    num_steps: int = 8  # Keep low for fast UI feedback


@router.post("/hidream")
async def generate_hidream_image(req: GenerationRequest, background_tasks: BackgroundTasks):
    """
    Trigger a HiDream generation. In a real implementation this would
    load the model once and reuse it.
    """
    job_id = str(uuid4())

    # For MVP we just acknowledge. A proper implementation would:
    # 1. Load the HiDream model (expensive)
    # 2. Run generation
    # 3. Save image
    # 4. Stream progress

    return {
        "job_id": job_id,
        "status": "queued",
        "implemented": False,
        "message": "HiDream generation started (MVP stub). Full implementation coming soon.",
        "prompt": req.prompt,
    }
