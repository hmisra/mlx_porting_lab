from fastapi import APIRouter, HTTPException

router = APIRouter()

SUPPORTED_ADAPTERS = [
    {
        "name": "hf_mlx_lm",
        "display_name": "Hugging Face + mlx-lm",
        "description": "Best for standard models already supported by mlx-lm (Llama, Qwen, Mistral, etc.)",
        "effort": "very_low",
        "recommended_for": "Most users starting out",
    },
    {
        "name": "synthetic_tiny",
        "display_name": "Synthetic Tiny (Reference)",
        "description": "Reference implementation showing how to write a full custom adapter with parity validation.",
        "effort": "reference_only",
        "recommended_for": "Learning how to build custom adapters",
    },
    {
        "name": "hidream",
        "display_name": "HiDream-O1 Image",
        "description": "Specialized support for HiDream diffusion-in-LLM models. Complex custom port.",
        "effort": "high",
        "recommended_for": "Users specifically working with HiDream-style models",
    },
    {
        "name": "personaplex",
        "display_name": "PersonaPlex (NVIDIA)",
        "description": "Placeholder. Full support for DepFormer + audio not yet implemented.",
        "effort": "not_implemented",
        "recommended_for": "Future work / experimentation",
    },
]


@router.get("/", response_model=list[dict])
async def list_adapters():
    """Return all supported adapters with honest effort guidance."""
    return SUPPORTED_ADAPTERS


@router.get("/{adapter_name}")
async def get_adapter_info(adapter_name: str):
    """Get detailed information about a specific adapter."""
    for adapter in SUPPORTED_ADAPTERS:
        if adapter["name"] == adapter_name:
            return adapter
    raise HTTPException(status_code=404, detail="Adapter not found")
