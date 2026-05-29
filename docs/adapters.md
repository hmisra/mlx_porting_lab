# Adapters

An adapter is the strategy that knows how to port one family of models. The manifest
selects one by name; the pipeline drives it through six methods (see
[Architecture: the ModelPortAdapter interface](architecture.md#the-modelportadapter-interface)).
This page covers the four adapters that ship today, the effort gradient between them,
and a step-by-step guide to writing your own.

## The four adapters and the effort gradient

The adapters span a deliberate range of effort. Start at the cheapest option that fits
your model and only move down the list when you need to.

| Adapter | Effort | What it does | When to use it |
| --- | --- | --- | --- |
| `hf_mlx_lm` | very low | Shells out to `python -m mlx_lm convert` for the source repo. | Standard Hugging Face decoder LMs that `mlx-lm` already supports (Llama, Qwen, Mistral, and similar). Try this first. |
| `synthetic_tiny` | reference | Self-contained PyTorch -> MLX port with real logit parity. No downloads. | Learning the framework and as the template for a new custom adapter. |
| `hidream` | high | Custom port of HiDream-O1 image models, with weight remapping, optional quantization, and a smoke generation. | HiDream-style diffusion-in-LLM models specifically. |
| `personaplex` | not implemented | Placeholder returning mocked data. | Future work; do not expect a real port yet. |

The registry that maps a name to an instance is `get_adapter` in
`src/mlx_porting_lab/cli.py`. The Studio surfaces the same four with display names and
honest effort labels (`api/app/routers/adapters.py`).

### `hf_mlx_lm` (very low effort)

The fast path. `convert_weights` reads `manifest.source.hf_repo` and runs:

```
python -m mlx_lm convert --hf-path <repo> --mlx-path <output_dir>
```

If `manifest.target.quantization` is set (for example `q4`), it appends
`-q --q-bits 4`. The output directory is removed first because `mlx_lm convert` fails if
it already exists. `validate` simply checks that `config.json` exists in the output
directory. `build_target_model`, `load_source_weights`, and `load_target_weights` are
no-ops because `mlx_lm` owns the whole conversion. This adapter does no in-process MLX
work itself beyond invoking `mlx_lm`.

### `synthetic_tiny` (reference)

The canonical full implementation and the template for custom adapters. It generates a
deterministic tiny PyTorch transformer, builds the matching MLX model
(`TinyTransformerMLX`), converts the weights with a declarative rule list via
`apply_key_map`, loads them with `tree_unflatten` + `model.update`, and (when
`validation.parity.enabled`) compares PyTorch and MLX logits against the manifest's
tolerances. It writes `source_model.safetensors` and `model.safetensors` into the output
directory in addition to the report. See the walkthrough in
[Getting started](getting-started.md#your-first-conversion-the-synthetic-reference).

### `hidream` (high effort)

A real but specialized port. The adapter file
(`src/mlx_porting_lab/adapters/hidream.py`) is thin glue; the model components,
remapping, and generation live in `src/mlx_porting_lab/hidream/`. It needs the
`[hidream]` extra (`mlx-vlm`, `huggingface_hub`, `pillow`).

- `inspect_source` downloads only the repo's JSON files and reads
  `model.safetensors.index.json` to count tensors.
- `load_source_weights` downloads the full snapshot and loads every shard.
- `convert_weights` remaps each key with `remap_hf_to_mlx`, optionally quantizes
  eligible 2-D weights (skipping embeddings, norms, biases, and custom heads), splits
  the result into backbone weights and custom-head weights, writes
  `model.safetensors` plus `extras/custom_heads.safetensors`, copies through the config
  and tokenizer files, and records `mlx_lab_meta.json`.
- `build_target_model` returns a lazy wrapper so the MLX model is only loaded once
  weights exist on disk; `load_target_weights` triggers that load.
- `validate` runs a short `run_local_generation` and passes if it produces
  `smoke_validation.png`. On failure it returns a structured `ValidationReport` with the
  exception type and message.

### `personaplex` (not implemented)

A placeholder for the NVIDIA `nvidia/personaplex-7b-v1` model. It returns mocked
inspection keys and mocked source weights so manifest loading, `mlx-port inspect`, and
the basic key-mapping tests succeed. `convert_weights` performs a few illustrative key
substitutions; `build_target_model` and `load_target_weights` are no-ops; `validate`
returns `passed=True` with a mocked smoke note. Full DepFormer, Mimi audio tokenizer,
voice embeddings, and audio parity are not implemented. The model is gated, so real
usage would require `huggingface-cli login`.

## Write your own adapter

Use `synthetic_tiny` as the template. The goal is a class that subclasses
`ModelPortAdapter`, sets `name`, and implements the six methods.

### 1. Create the adapter module

Add `src/mlx_porting_lab/adapters/my_adapter.py`:

```python
from typing import Any, Dict

from mlx_porting_lab.adapters.base import (
    ModelPortAdapter,
    SourceInspection,
    ValidationReport,
)
from mlx_porting_lab.conversion.manifest import PortManifest


class MyAdapter(ModelPortAdapter):
    name = "my_adapter"

    def inspect_source(self, manifest: PortManifest) -> SourceInspection:
        ...

    def build_target_model(self, manifest: PortManifest) -> Any:
        ...

    def load_source_weights(self, manifest: PortManifest) -> Dict[str, Any]:
        ...

    def convert_weights(self, source_weights, manifest, inspection) -> Dict[str, Any]:
        ...

    def load_target_weights(self, model: Any, converted_weights: Dict[str, Any], strict: bool) -> None:
        ...

    def validate(self, manifest: PortManifest, model: Any, converted_weights: Dict[str, Any]) -> ValidationReport:
        ...
```

### 2. Implement the six methods and their contracts

The pipeline (`run_conversion_pipeline`) calls these in order. Honor these contracts so
the pipeline, the report, and the `strict_load` flag behave correctly.

- **`inspect_source(manifest) -> SourceInspection`.** Report the number of source
  tensors and their key names. This runs before any model is built, and its result is
  passed to `convert_weights`. Return `SourceInspection(num_source_tensors=N, keys=[...])`.
  Keep it cheap: HiDream, for example, reads only the index JSON here.

- **`build_target_model(manifest) -> Any`.** Construct the empty MLX target model. This
  is only called when MLX is available and the run is not in `skip_mlx_runtime` mode, so
  it is safe to import MLX here. You may return `None` (if there is no in-process model)
  or a lazy wrapper (as HiDream does).

- **`load_source_weights(manifest) -> Dict[str, Any]`.** Return a flat dict mapping
  source keys to tensor values (NumPy arrays, MLX arrays, or framework tensors,
  depending on what your `convert_weights` expects). The synthetic adapter returns NumPy
  arrays; HiDream returns MLX arrays.

- **`convert_weights(source_weights, manifest, inspection) -> Dict[str, Any]`.** Produce
  the MLX-layout weight dict. For PyTorch-style transformers, reuse `apply_key_map` with
  a rule list (see [Architecture: key-mapping transforms](architecture.md#key-mapping-transforms)).
  This is also where most adapters persist the converted weights (e.g.
  `model.safetensors`) into `manifest.target.output_dir`. Return the converted dict; the
  pipeline reports its length.

- **`load_target_weights(model, converted_weights, strict) -> None`.** Populate the
  model. `strict` comes from `manifest.validation.strict_load`. MLX models take a nested
  parameter tree, so a common pattern is:

  ```python
  import mlx.core as mx
  from mlx.utils import tree_unflatten

  mx_weights = {k: mx.array(v) for k, v in converted_weights.items()}
  model.update(tree_unflatten(list(mx_weights.items())))
  ```

  Use `strict` to decide whether to require an exact key match. This method is only
  called when a model was built.

- **`validate(manifest, model, converted_weights) -> ValidationReport`.** Run your
  checks and return `ValidationReport(passed=bool, details={...})`. The `details` dict is
  merged into the report's `validation` block verbatim, so give it a stable, readable
  shape. Gate optional work on `manifest.validation.parity.enabled` and
  `manifest.validation.smoke.enabled`.

The two value objects come from `src/mlx_porting_lab/adapters/base.py`:

- `SourceInspection(num_source_tensors: int = 0, keys: list[str] = None)`
- `ValidationReport(passed: bool, details: Dict[str, Any])`

### 3. Register it in `get_adapter`

Add a branch to `get_adapter` in `src/mlx_porting_lab/cli.py` so the manifest's
`adapter` name resolves to your class:

```python
elif adapter_name == "my_adapter":
    from mlx_porting_lab.adapters.my_adapter import MyAdapter
    return MyAdapter()
```

The imports are lazy on purpose: each branch imports its adapter only when selected, so
an adapter's heavy dependencies (MLX, `mlx-vlm`) are not pulled in unless that adapter
is used.

### 4. Write a manifest and run it

Create a manifest with `adapter: my_adapter` (see [Manifests](manifests.md)) and run:

```bash
mlx-port inspect --manifest examples/manifests/my_adapter.yaml
mlx-port convert-and-validate --manifest examples/manifests/my_adapter.yaml
```

Add tests modeled on `tests/test_synthetic_tiny_conversion.py` (full parity, needs MLX)
and `tests/test_key_mapping.py` (MLX-free rule checks) where applicable.

## How parity validation works

Parity is a numerical comparison between the source model's output and the ported MLX
model's output. The synthetic adapter is the worked example.

1. The manifest sets `validation.parity.enabled: true` and tolerances under
   `validation.parity.tolerance` (`max_abs_error`, `cosine_similarity`).
2. In `validate`, the adapter builds the reference (PyTorch) model and the ported (MLX)
   model, feeds both the same deterministic input, and collects their outputs.
3. It calls `compute_max_abs_error` and `compute_cosine_similarity` from
   `src/mlx_porting_lab/validation/parity.py`. The first is the maximum element-wise
   absolute difference; the second is cosine similarity over the flattened outputs.
4. The check passes when `max_abs_error <= tolerance.max_abs_error` and
   `cosine_similarity >= tolerance.cosine_similarity`.
5. The result is recorded under `validation.logits_parity` in the report
   (`enabled`, `max_abs_error`, `cosine_similarity`, `passed`). A failing parity check
   sets the overall report `passed` to false.

Adapters that do not implement numerical parity should leave `parity.enabled: false` and
use a smoke check instead (`hf_mlx_lm` checks output files exist; `hidream` generates a
small validation image). Parity requires MLX on Apple Silicon, so on a machine without
MLX the pipeline skips `validate` entirely and records the skip in the report.
