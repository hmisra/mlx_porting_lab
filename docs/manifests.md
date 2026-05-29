# Manifests

A manifest is a YAML file that fully describes one conversion: which model, which
adapter, where the source lives, where the output goes, and what validation to run. It
parses into the `PortManifest` Pydantic model defined in
`src/mlx_porting_lab/conversion/manifest.py`. This page is the complete field reference,
followed by annotated examples for each adapter.

## Top-level structure

```yaml
model_id: <string>        # required
adapter: <string>         # required
source: { ... }           # required
target: { ... }           # required
validation: { ... }       # required
```

All five top-level keys are required by the model. The nested `source`, `target`, and
`validation` objects have their own required and optional fields, listed below.

## Field reference

### Top level (`PortManifest`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_id` | string | required | Logical name for this conversion. Used in logs and as the report's `model_id`. |
| `adapter` | string | required | Adapter to use. One of `hf_mlx_lm`, `synthetic_tiny`, `hidream`, `personaplex`. An unknown name raises a clear error. |
| `source` | object | required | Where and how to read the source model. See `SourceConfig`. |
| `target` | object | required | Where to write the converted model. See `TargetConfig`. |
| `validation` | object | required | What checks to run after conversion. See `ValidationConfig`. |

### `source` (`SourceConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `hf_repo` | string or null | `null` | Hugging Face repo id to download (e.g. `Qwen/Qwen2.5-0.5B-Instruct`). |
| `local` | bool or null | `false` | Treat the source as already local. The synthetic adapter sets this `true` because it generates weights in memory. |
| `config_file` | string or null | `"config.json"` | Name of the source config file within the repo/dir. |
| `weights_file` | string or null | `"model.safetensors"` | Name of the source weights file. |
| `tokenizer_file` | string or null | `null` | Optional tokenizer file name. Used by adapters that need it (e.g. PersonaPlex). |
| `mimi_file` | string or null | `null` | Optional Mimi audio tokenizer checkpoint name (PersonaPlex-specific). |
| `voices_file` | string or null | `null` | Optional voice-embeddings archive name (PersonaPlex-specific). |

Which `source` fields an adapter actually reads varies. `hf_mlx_lm` and `hidream` use
`hf_repo`; the synthetic adapter uses only `local`; PersonaPlex's example sets the audio
fields, but the adapter is a placeholder and does not yet consume them for real porting.

### `target` (`TargetConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `output_dir` | string | required | Directory for the converted model and the conversion report. Created if missing. Examples write under `artifacts/`. |
| `dtype` | string | `"fp16"` | Intended target dtype label (e.g. `fp16`, `bf16`, `fp32`). |
| `quantization` | string or null | `null` | Quantization spec like `q4`, `q6`, `q8`. `hf_mlx_lm` passes the numeric bits to `mlx_lm`; `hidream` quantizes eligible 2-D weights to that bit width. |

A note on `dtype` and `quantization` by adapter: `hf_mlx_lm` controls quantization via
`quantization` (it appends `-q --q-bits <n>` to the `mlx_lm` call); `hidream` reads
`quantization` to choose 4/6/8-bit quantization and otherwise keeps fp16/bf16; the
synthetic adapter operates at the dtype of its generated weights. Treat `dtype` as the
declared intent and read the adapter section in [Adapters](adapters.md) for exact
behavior.

### `validation` (`ValidationConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `strict_load` | bool | `true` | Passed to `load_target_weights` as `strict`. When set, the adapter is expected to require an exact parameter match. |
| `parity` | object | see below | Logit/output parity configuration. See `ParityConfig`. |
| `smoke` | object | see below | Smoke-test configuration. See `SmokeConfig`. |

#### `validation.parity` (`ParityConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Run a numerical parity comparison between source and target outputs. |
| `tolerance` | object | see below | Thresholds for the parity check. See `ToleranceConfig`. |

#### `validation.parity.tolerance` (`ToleranceConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `max_abs_error` | float | `1e-5` | Maximum allowed element-wise absolute error between source and target outputs. |
| `cosine_similarity` | float | `0.99999` | Minimum allowed cosine similarity between source and target outputs. |

#### `validation.smoke` (`SmokeConfig`)

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Run a smoke test (a single forward/generation that must not crash). |
| `optional` | bool | `false` | Treat a smoke failure as non-fatal. Useful for adapters where the smoke step depends on optional dependencies. |

Parity is only meaningful where an adapter implements it. The synthetic adapter runs a
real logit-parity comparison when `parity.enabled` is true. The other adapters do not
currently run numerical parity; their `validate` methods perform existence or smoke
checks. See [Adapters: how parity validation works](adapters.md#how-parity-validation-works).

## Annotated examples

The examples below mirror the files in `examples/manifests/`. Comments call out the
fields that matter for each adapter.

### `hf_mlx_lm` — standard Hugging Face model

```yaml
model_id: qwen2_0_5b
adapter: hf_mlx_lm           # delegates to "python -m mlx_lm convert"
source:
  hf_repo: Qwen/Qwen2.5-0.5B-Instruct   # the only source field this adapter needs
target:
  output_dir: artifacts/qwen2_0_5b
  dtype: bf16
  # quantization: q4         # uncomment to emit a 4-bit model (-q --q-bits 4)
validation:
  strict_load: true
  parity:
    enabled: false           # this adapter does not run numerical parity
  smoke:
    enabled: true            # asks the pipeline to smoke the result
```

To produce a quantized variant, set `target.quantization`:

```yaml
target:
  output_dir: artifacts/qwen2_0_5b_q4
  dtype: bf16
  quantization: q4
```

### `synthetic_tiny` — reference model with full parity

```yaml
model_id: synthetic_tiny
adapter: synthetic_tiny
source:
  local: true                # weights are generated in memory; no download
target:
  output_dir: artifacts/synthetic_tiny
  dtype: fp32
validation:
  strict_load: true
  parity:
    enabled: true            # runs a real PyTorch-vs-MLX logit comparison
    tolerance:
      max_abs_error: 1e-5
      cosine_similarity: 0.99999
```

This is the only example that exercises numerical parity, and it is the template to copy
when writing a new custom adapter.

### `hidream` — HiDream-O1 image model

```yaml
model_id: hidream_o1_image
adapter: hidream             # requires the [hidream] extra (mlx-vlm, huggingface_hub, pillow)
source:
  hf_repo: HiDream-ai/HiDream-O1-Image-Dev
  local: false
target:
  output_dir: artifacts/hidream_o1_image
  dtype: fp16
  quantization: q8           # quantizes eligible 2-D weights to 8-bit
validation:
  strict_load: false         # custom heads are loaded non-strictly
  parity:
    enabled: false
  smoke:
    enabled: true            # generates a small validation image
    optional: false
```

### `personaplex` — placeholder (NVIDIA)

```yaml
model_id: personaplex_7b_v1
adapter: personaplex         # placeholder: full DepFormer/audio porting not implemented
source:
  hf_repo: nvidia/personaplex-7b-v1            # gated; requires huggingface-cli login
  config_file: config.json
  weights_file: model.safetensors
  tokenizer_file: tokenizer_spm_32k_3.model
  mimi_file: tokenizer-e351c8d8-checkpoint125.safetensors
  voices_file: voices.tgz
target:
  output_dir: artifacts/personaplex_7b_v1
  dtype: bf16
  quantization: null
validation:
  strict_load: true
  parity:
    enabled: false
  smoke:
    enabled: true
    optional: true           # smoke is mocked; marked optional
```

This manifest exists so manifest loading, `inspect`, and the basic key-mapping tests
succeed. The adapter returns mocked data; it does not perform a real port.

## Validating a manifest

- From the CLI, `mlx-port inspect --manifest <file>` loads and parses the manifest (a
  malformed manifest fails here) and runs the adapter's inspection.
- From the Studio API, `POST /api/manifests/validate` parses the manifest with
  `PortManifest` and returns `{"valid": true, ...}` or `{"valid": false, "error": ...}`.

See [CLI reference](cli.md) and [Studio](studio.md) for details.
