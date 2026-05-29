# Getting started

This guide takes you from a clean checkout to two completed conversions: the synthetic
reference model (full parity, no downloads) and a real Hugging Face model through
`mlx-lm`. By the end you will understand the manifest -> adapter -> report loop that
everything else in the project builds on.

## Platform note

MLX targets Apple Silicon / Metal. The conversions below were verified end to end
natively on Apple Silicon. The CLI and the lightweight test suite import without MLX
and run on Linux and macOS, but the synthetic parity step and any real MLX compute
require MLX on Apple Silicon. The Studio runs in Docker as a control plane, but real
MLX compute inside a Linux container currently fails. Run real conversions natively.

## Prerequisites

- macOS on Apple Silicon (M-series) for real conversions. Intel macOS and Linux can
  run the CLI surface and the lightweight tests, but not MLX compute.
- Python 3.10, 3.11, or 3.12.
- [`uv`](https://github.com/astral-sh/uv) for environment and dependency management.
  Any virtualenv plus `pip` works too; the commands below use `uv`.
- For real Hugging Face models, network access and, for gated repos, a Hugging Face
  account and token.

## Install (native)

From the repository root:

```bash
uv venv
source .venv/bin/activate
uv pip install -e '.[dev]'
```

The `[dev]` extra adds the test and lint tooling. There is also an optional `[hidream]`
extra that pulls `mlx-vlm`, `huggingface_hub`, and `pillow` for the HiDream adapter:

```bash
uv pip install -e '.[hidream]'
```

Installing the package puts a console entry point on your `PATH`:

```bash
mlx-port --help
```

`mlx-port` maps to `mlx_porting_lab.cli:main`. If the entry point is not found, make
sure your virtualenv is activated.

### Verify the install

The lightweight test set runs without MLX on both Linux and macOS:

```bash
python -m pytest \
  tests/test_manifest.py \
  tests/test_key_mapping.py \
  tests/test_cli_smoke.py \
  tests/test_parity_math.py \
  tests/test_optional_personaplex_manifest.py \
  tests/test_hidream_helpers.py -q
```

On Apple Silicon with MLX installed, the full synthetic parity test also runs:

```bash
python -m pytest tests/test_synthetic_tiny_conversion.py -q
```

## Your first conversion: the synthetic reference

The `synthetic_tiny` adapter is a self-contained reference. It generates a small
deterministic PyTorch transformer in memory, builds the equivalent MLX model, converts
the weights, loads them, and (when parity is enabled in the manifest) compares the
PyTorch and MLX logits. Nothing is downloaded.

The example manifest lives at `examples/manifests/synthetic_tiny.yaml`:

```yaml
model_id: synthetic_tiny
adapter: synthetic_tiny
source:
  local: true
target:
  output_dir: artifacts/synthetic_tiny
  dtype: fp32
validation:
  strict_load: true
  parity:
    enabled: true
    tolerance:
      max_abs_error: 1e-5
      cosine_similarity: 0.99999
```

Run the full pipeline including validation:

```bash
mlx-port convert-and-validate --manifest examples/manifests/synthetic_tiny.yaml
```

You will see log lines for each pipeline stage (inspect, convert, validation result),
for example:

```
Starting conversion for synthetic_tiny using adapter synthetic_tiny
Inspected source: 16 tensors found.
Converted 18 tensors.
Validation passed: True
```

The converted-tensor count differs from the inspected count because the QKV projection
is split (one PyTorch tensor becomes three MLX tensors); see
[Architecture](architecture.md#key-mapping-transforms) for the transform list.

### Read the report

Every run writes `conversion_report.json` and `conversion_report.md` into the manifest's
`target.output_dir` (here `artifacts/synthetic_tiny/`). The synthetic adapter also
writes `source_model.safetensors` and the converted `model.safetensors` there.

Print the JSON report with the `report` subcommand:

```bash
mlx-port report --artifact-dir artifacts/synthetic_tiny
```

The JSON has this shape (values abbreviated):

```json
{
  "model_id": "synthetic_tiny",
  "adapter": "synthetic_tiny",
  "source": { "local": true, "config_file": "config.json", "...": "..." },
  "target": { "output_dir": "artifacts/synthetic_tiny", "dtype": "fp32", "quantization": null },
  "environment": {
    "python": "3.11...",
    "platform": "macOS-...",
    "mlx_available": true,
    "apple_silicon": true
  },
  "inspection": { "num_source_tensors": 16, "keys_inspected": 16 },
  "validation": {
    "strict_load": true,
    "logits_parity": {
      "enabled": true,
      "max_abs_error": 0.0000012,
      "cosine_similarity": 1.0,
      "passed": true
    },
    "smoke": { "enabled": false }
  },
  "artifacts": { "output_dir": "artifacts/synthetic_tiny" }
}
```

The `validation.logits_parity` block is the key result for the synthetic model: it
reports the measured max absolute error and cosine similarity against the parity
tolerances from your manifest, and whether they passed.

If you run this on a machine without MLX, the pipeline still produces a report, but the
model-build and validation steps are skipped and `validation` records
`{"skipped": "MLX runtime unavailable"}`. The synthetic parity result above requires
MLX on Apple Silicon.

## Your next conversion: a real Hugging Face model

For standard Hugging Face models that `mlx-lm` already supports (Llama, Qwen, Mistral,
and similar), use the `hf_mlx_lm` adapter. It shells out to `python -m mlx_lm convert`,
so it is the lowest-effort path and the right first thing to try.

The example manifest at `examples/manifests/smollm2_135m.yaml` converts a small model:

```yaml
model_id: smollm2_135m
adapter: hf_mlx_lm
source:
  hf_repo: HuggingFaceTB/SmolLM2-135M-Instruct
target:
  output_dir: artifacts/smollm2_135m
  dtype: bf16
validation:
  strict_load: true
  parity:
    enabled: false
  smoke:
    enabled: true
```

Run it:

```bash
mlx-port convert-and-validate --manifest examples/manifests/smollm2_135m.yaml
```

The adapter downloads the source repo and writes an MLX-format model
(`config.json`, weights, tokenizer files) into `artifacts/smollm2_135m/`. Validation
for this adapter checks that `config.json` exists in the output directory, then the
pipeline writes the conversion report as usual.

To produce a quantized model, set `target.quantization` to a value like `q4` or `q8`.
The adapter passes that through to `mlx_lm` as `-q --q-bits <n>`:

```yaml
target:
  output_dir: artifacts/smollm2_135m_q4
  dtype: bf16
  quantization: q4
```

### Gated repositories

Some repos (including the NVIDIA PersonaPlex model) are gated on Hugging Face. Log in
first:

```bash
huggingface-cli login
```

The `convert` subcommand accepts an `--allow-gated` flag. See
[CLI reference](cli.md#convert) and [Troubleshooting](troubleshooting.md#gated-hugging-face-models).

## Where to go next

- [Manifests](manifests.md) for the complete field reference.
- [Adapters](adapters.md) to understand the four adapters and to write your own.
- [Studio](studio.md) to drive conversions from the browser.
