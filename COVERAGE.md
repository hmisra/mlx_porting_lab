# MLX Porting Coverage Assessment
**Project**: mlx-porting-lab  
**Date**: Post major cleanup & refactoring (2026)  
**Goal**: Honest answer to "What is the real coverage for porting *any* model to MLX?"

---

## Executive Summary

**Short answer**:

- **Standard / well-supported Hugging Face models** (Llama, Qwen2, Mistral, Gemma, Phi, etc.): **Excellent coverage** with very low effort via the `hf_mlx_lm` adapter (delegates to the official `mlx-lm` converter).
- **Slightly custom architectures** (different QKV layout, renamed layers, etc.): **Good coverage** if you are willing to write a custom adapter + key mapping rules. The framework gives you solid structure.
- **Complex custom models** (multimodal hybrids, diffusion-in-LLM like HiDream, heavy custom components): **Framework provides excellent scaffolding**, but you will still do substantial custom porting work (similar to what was required for HiDream).
- **Gated / highly specialized NVIDIA-style models** (e.g. PersonaPlex): **Minimal to no real coverage** today.

The tool is a **high-quality framework for building porting pipelines**, not a universal "point at any model and it just works" converter.

---

## Current Adapter Landscape (Post-Fixes)

### 1. `hf_mlx_lm` — The "Automatic" Path (Best Coverage)

**How it works**: Simply shells out to `python -m mlx_lm convert`.

**Real coverage**:
- Very high for the hundreds of models already well supported by `mlx-lm`.
- Quantization support is passed through.
- Validation is weak (just checks if `config.json` exists after conversion).

**Effort level**: Lowest possible.
**When to use**: First thing you should try for any new model.

**Limitation**: If `mlx-lm` doesn't support your architecture well, this path gives you nothing.

### 2. `synthetic_tiny` — The Reference Implementation

This is **not** meant for real models. It exists to prove the framework works for fully custom ports.

**What it demonstrates**:
- Full implementation of the 5-method `ModelPortAdapter` interface.
- Use of the generic `apply_key_map` + transforms (especially the critical `split_qkv_weight` / `split_qkv_bias` for `nn.MultiheadAttention`).
- Proper MLX weight loading with `tree_unflatten`.
- End-to-end parity validation (logits + cosine similarity).

**Effort shown**: Even a tiny transformer still required ~70 lines of conversion rules + parity logic.

This is the best artifact in the repo for understanding the *cost* of a custom port.

### 3. `hidream` — Complex Custom Port Example (Now Much Cleaner)

After the major refactoring:
- Model components, generation logic, flow matching, and pipeline helpers were moved into the central `mlx_porting_lab/hidream/` package.
- The adapter itself is now thin glue (~180 lines).
- The hard work (Qwen3-VL + custom diffusion heads + flow matching + complicated mRoPE) is now reusable.

**Effort level**: High.
Even with all the centralization, supporting something like HiDream requires:
- Hundreds of lines of custom MLX model code.
- Complex generation pipeline.
- Special quantization handling.
- Deep understanding of the upstream architecture.

**Positive note**: The centralization we did makes this class of model *much* easier to maintain or fork for similar future models.

### 4. `personaplex` — Placeholder

Explicitly documented as experimental/placeholder. Only enough code to make the manifest + basic tests pass. No real DepFormer / audio logic exists.

**Current coverage**: Effectively zero for the actual model.

---

## What "Porting Any Model" Actually Means

| Model Type                        | Effort Level      | Path                              | Notes |
|-----------------------------------|-------------------|-----------------------------------|-------|
| Standard HF (supported by mlx-lm) | Very Low          | `hf_mlx_lm` adapter               | Best experience |
| Standard HF + minor differences   | Low–Medium        | Custom adapter + key_mapping      | Feasible |
| Complex custom (HiDream-like)     | High              | Full custom adapter + helpers     | Possible but significant work |
| Highly specialized (PersonaPlex)  | Very High         | Major new development             | Not realistically covered today |
| Completely novel architecture     | Very High         | Major new development             | Framework helps, but you're mostly on your own |

**Key insight**: The generic `key_mapping.py` layer (with its 6 transforms) is useful but limited. It shines for structural renaming and QKV splitting. It does **not** solve semantic or architectural differences.

---

## Framework Strengths (After All Fixes)

- Clean `ModelPortAdapter` interface + Pydantic manifests.
- Good separation (especially post HiDream centralization).
- Excellent testing reference (`synthetic_tiny` + parity).
- Proper optional dependencies (`[hidream]` extra).
- Much better maintainability after deduplication and slimming.

---

## Honest Limitations

- No architecture auto-detection.
- Key remapping is rule-based and manual.
- Heavy custom models still require deep porting work.
- PersonaPlex (and similar gated complex models) have almost no support.
- Long-running or very large model conversions have limited UX/tooling.

---

## Recommendations

1. **For most users**: Start with the `hf_mlx_lm` path. Only write custom adapters when `mlx-lm` can't handle your model.
2. **For custom work**: Use `synthetic_tiny` as your template and the new `hidream/` package as the example of how to structure complex reusable components.
3. **For the project maintainers**: The biggest coverage improvements would come from:
   - Stronger generic conversion helpers (beyond simple key remapping).
   - Better support for common custom patterns (alternative attention, MoE, etc.).
   - More real (non-placeholder) adapters for interesting models.

---

## How to Verify / Experiment Yourself

```bash
# Standard models (lowest effort)
mlx-port convert-and-validate --manifest examples/manifests/qwen2_0_5b.yaml

# See what a full custom port looks like
pytest tests/test_synthetic_tiny_conversion.py -q -rA

# See the (now centralized) complex custom port
ls -la src/mlx_porting_lab/hidream/
```

---

*This assessment reflects the state of the project after the major 2026 cleanup and refactoring pass.*
