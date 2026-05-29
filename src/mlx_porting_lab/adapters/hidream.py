"""
Thin HiDream adapter for the mlx-porting-lab conversion pipeline.

All reusable model components, remapping logic, and generation code live
in `mlx_porting_lab.hidream.*`. This file only contains the adapter glue.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

try:
    import mlx.core as mx
except ImportError as e:
    raise ImportError(
        "mlx failed to import ("
        + str(e)
        + "). On Linux install 'mlx[cpu]' (provides libmlx.so); on Apple Silicon plain 'mlx' is correct."
    ) from e

from mlx_porting_lab.adapters.base import ModelPortAdapter, SourceInspection, ValidationReport
from mlx_porting_lab.conversion.manifest import PortManifest
from mlx_porting_lab.hidream.generation import run_local_generation

# === Central HiDream implementation (single source of truth) ===
from mlx_porting_lab.hidream.model import (
    CUSTOM_HEAD_PREFIXES,
    HiDreamConfig,
    build_hidream_wrapper,
    remap_hf_to_mlx,
)


class LazyHiDreamModel:
    """Lazy wrapper so we don't try to load the MLX model before weights exist."""

    def __init__(self, adapter, manifest):
        self.adapter = adapter
        self.manifest = manifest
        self.model = None
        self.processor = None

    def load(self):
        if self.model is None:
            self.model, self.processor = self.adapter._actual_build_model(self.manifest)


class HiDreamAdapter(ModelPortAdapter):
    name = "hidream"

    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        source_id = manifest.source.hf_repo or "HiDream-ai/HiDream-O1-Image-Dev"
        print(f"Inspecting source repository: {source_id}")

        try:
            from huggingface_hub import snapshot_download

            src_dir = snapshot_download(source_id, allow_patterns=["*.json"])
            idx_path = Path(src_dir) / "model.safetensors.index.json"
            if idx_path.exists():
                idx = json.loads(idx_path.read_text())
                weight_map = idx.get("weight_map", {})
                return SourceInspection(
                    num_source_tensors=len(weight_map), keys=list(weight_map.keys())
                )
        except Exception as e:
            print(f"Warning during inspection: {e}")

        return SourceInspection(num_source_tensors=0, keys=[])

    def build_target_model(self, manifest: PortManifest) -> Any:
        return LazyHiDreamModel(self, manifest)

    def _actual_build_model(self, manifest: PortManifest) -> Any:
        try:
            from mlx_vlm import load as mlx_vlm_load
        except ImportError as exc:
            raise RuntimeError("mlx-vlm is not installed or available.") from exc

        output_dir = manifest.target.output_dir
        print(f"Loading backbone from {output_dir}...")
        backbone, processor = mlx_vlm_load(output_dir)

        cfg = HiDreamConfig()
        model = build_hidream_wrapper(cfg, backbone)

        custom_path = Path(output_dir) / "extras" / "custom_heads.safetensors"
        if custom_path.exists():
            custom_weights = mx.load(str(custom_path))
            model.load_weights(list(custom_weights.items()), strict=False)
            print(f"Loaded custom heads from {custom_path}")

        return model, processor

    def load_source_weights(self, manifest: PortManifest) -> dict[str, Any]:
        source_id = manifest.source.hf_repo or "HiDream-ai/HiDream-O1-Image-Dev"
        from huggingface_hub import snapshot_download

        print(f"Downloading/resolving model snapshots for {source_id}...")
        src_dir = Path(snapshot_download(source_id))

        idx_path = src_dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"no model.safetensors.index.json under {src_dir}")
        idx = json.loads(idx_path.read_text())
        shard_names = sorted({v for v in idx["weight_map"].values()})
        shard_paths = [src_dir / name for name in shard_names]

        weights = {}
        for p in shard_paths:
            print(f"Loading shard {p.name}...")
            shard = mx.load(str(p))
            for k, v in shard.items():
                weights[k] = v
        return weights

    def convert_weights(
        self,
        source_weights: dict[str, Any],
        manifest: PortManifest,
        inspection: SourceInspection,
    ) -> dict[str, Any]:
        out_dir = Path(manifest.target.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print("Remapping weights from PyTorch format to MLX format...")
        remapped = {}
        for k, v in source_weights.items():
            mlx_key = remap_hf_to_mlx(k)
            if getattr(v, "dtype", None) == mx.float32:
                v = v.astype(mx.bfloat16)
            remapped[mlx_key] = v

        bits = 16
        if manifest.target.quantization:
            bits = int(manifest.target.quantization.replace("q", ""))

        if bits in (4, 6, 8):
            print(f"Quantizing weights to {bits}-bit...")
            quantized = {}
            for k, v in remapped.items():
                if any(k.startswith(p) for p in CUSTOM_HEAD_PREFIXES):
                    quantized[k] = v
                    continue
                if (
                    getattr(v, "ndim", 0) != 2
                    or "embed_tokens" in k
                    or "norm" in k
                    or k.endswith(".bias")
                ):
                    quantized[k] = v
                    continue
                try:
                    qw, scales, biases = mx.quantize(v, group_size=64, bits=bits)
                    base = k[: -len(".weight")] if k.endswith(".weight") else k
                    quantized[k] = qw
                    quantized[base + ".scales"] = scales
                    quantized[base + ".biases"] = biases
                except Exception as e:
                    print(f"Warning: could not quantize {k}: {e}; keeping original fp")
                    quantized[k] = v
            remapped = quantized

        backbone = {
            k: v
            for k, v in remapped.items()
            if not any(k.startswith(p) for p in CUSTOM_HEAD_PREFIXES)
        }
        custom = {
            k: v for k, v in remapped.items() if any(k.startswith(p) for p in CUSTOM_HEAD_PREFIXES)
        }

        out_path = out_dir / "model.safetensors"
        print(f"Saving backbone weights ({len(backbone)} tensors) to {out_path} ...")
        mx.save_safetensors(str(out_path), backbone)

        extras_dir = out_dir / "extras"
        extras_dir.mkdir(exist_ok=True)
        custom_path = extras_dir / "custom_heads.safetensors"
        print(f"Saving custom head weights ({len(custom)} tensors) to {custom_path} ...")
        mx.save_safetensors(str(custom_path), custom)

        source_id = manifest.source.hf_repo or "HiDream-ai/HiDream-O1-Image-Dev"
        from huggingface_hub import snapshot_download

        src_dir = Path(snapshot_download(source_id))

        keep = {
            "config.json",
            "configuration.json",
            "generation_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "chat_template.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "README.md",
        }
        for name in keep:
            src = src_dir / name
            if src.exists():
                shutil.copy2(src, out_dir / name)

        cfg_path = out_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            if bits == 16:
                cfg.pop("quantization", None)
            else:
                cfg["quantization"] = {"group_size": 64, "bits": bits}
            cfg_path.write_text(json.dumps(cfg, indent=2))

        (out_dir / "mlx_lab_meta.json").write_text(
            json.dumps(
                {
                    "format": "hidream-o1-mlx-lab/v0",
                    "bits": bits,
                    "group_size": 64,
                    "source": str(src_dir),
                },
                indent=2,
            )
        )

        return remapped

    def load_target_weights(
        self, model: Any, converted_weights: dict[str, Any], strict: bool
    ) -> None:
        if isinstance(model, LazyHiDreamModel):
            model.load()

    def validate(
        self, manifest: PortManifest, model: Any, converted_weights: dict[str, Any]
    ) -> ValidationReport:
        try:
            if isinstance(model, LazyHiDreamModel):
                model.load()
                wrapped_model = model.model
                processor = model.processor
            else:
                wrapped_model, processor = model

            output_dir = manifest.target.output_dir
            prompt = "a cute red mushroom on green moss"
            output_img_path = os.path.join(output_dir, "smoke_validation.png")

            print("Running smoke validation generator...")
            run_local_generation(
                model=wrapped_model,
                processor=processor,
                prompt=prompt,
                output_path=output_img_path,
                num_steps=5,
                width=512,
                height=512,
            )

            passed = os.path.exists(output_img_path)
            return ValidationReport(
                passed=passed, details={"smoke_generation": passed, "path": output_img_path}
            )
        except Exception as e:
            # Keep the stack trace visible during development but return structured failure
            import traceback

            traceback.print_exc()
            return ValidationReport(
                passed=False, details={"error": str(e), "type": type(e).__name__}
            )
