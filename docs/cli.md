# CLI reference

The package installs a console entry point, `mlx-port`, which maps to
`mlx_porting_lab.cli:main`. It exposes five subcommands. A subcommand is required; with
none, argparse prints usage and exits.

```bash
mlx-port <command> [options]
```

| Command | Purpose | Runs MLX build + validation? |
| --- | --- | --- |
| [`inspect`](#inspect) | Load the manifest and report source tensors. | No |
| [`convert`](#convert) | Run the pipeline without building/validating the MLX model. | No (skips MLX runtime) |
| [`validate`](#validate) | Parsed but a no-op. Use `convert-and-validate`. | No (does nothing) |
| [`convert-and-validate`](#convert-and-validate) | Run the full pipeline including validation. | Yes (when MLX is available) |
| [`report`](#report) | Print a previously written JSON report. | No |

All of `inspect`, `convert`, `validate`, and `convert-and-validate` take
`--manifest <path>` and begin by loading the manifest (a malformed manifest fails here)
and resolving its adapter. `report` takes `--artifact-dir <dir>` instead.

## inspect

Load the manifest, resolve the adapter, and run the adapter's `inspect_source`. Prints
the source tensor count and the first few keys. Does not build a model or write a
report.

```bash
mlx-port inspect --manifest examples/manifests/synthetic_tiny.yaml
```

Expected output (truncated key list is intentional):

```
Inspection complete: 16 tensors, keys: ['embed.weight', 'layers.0.norm1.weight', ...]...
```

Use `inspect` to confirm a manifest parses and to preview the source key names before a
full conversion.

## convert

Run the pipeline with `skip_mlx_runtime=True`. This performs inspect, load source
weights, convert weights, and writes the conversion report, but skips
`build_target_model`, `load_target_weights`, and `validate`. Use it to produce converted
artifacts without paying for (or requiring) the MLX model build and validation.

```bash
mlx-port convert --manifest examples/manifests/qwen2_0_5b.yaml
```

It accepts an additional flag:

| Flag | Meaning |
| --- | --- |
| `--allow-gated` | Opt in to converting a gated Hugging Face repo. Pair with a prior `huggingface-cli login`. |

Expected output (stage logs from the pipeline):

```
Starting conversion for qwen2_0_5b using adapter hf_mlx_lm
Inspected source: 0 tensors found.
Delegating conversion to mlx_lm for Qwen/Qwen2.5-0.5B-Instruct
...
Converted 0 tensors.
Validation skipped due to missing MLX runtime.
```

For `hf_mlx_lm` the inspect count and converted count are `0` because `mlx_lm` owns the
weight handling; the real output is the MLX model written into `target.output_dir`.

## validate

Parsed by the CLI for forward compatibility, but currently a no-op: it loads the
manifest and resolves the adapter, then does nothing else. To validate a model, use
`convert-and-validate`.

```bash
mlx-port validate --manifest examples/manifests/synthetic_tiny.yaml
# (no validation is performed)
```

The Studio reflects this: when the UI sends a `validate` command it is routed to
`convert-and-validate` server-side.

## convert-and-validate

Run the full pipeline. When MLX is available, this builds the target model, loads the
converted weights, runs the adapter's `validate`, and writes the report. When MLX is not
available, the build and validation steps are skipped and the report records the skip.

```bash
mlx-port convert-and-validate --manifest examples/manifests/synthetic_tiny.yaml
```

Expected output on Apple Silicon with MLX and parity enabled:

```
Starting conversion for synthetic_tiny using adapter synthetic_tiny
Inspected source: 16 tensors found.
Converted 18 tensors.
Validation passed: True
```

This writes `conversion_report.json` and `conversion_report.md` into the manifest's
`target.output_dir` (for the example, `artifacts/synthetic_tiny/`), along with the
adapter's own artifacts. See [Getting started](getting-started.md#read-the-report) for
the report shape and [Manifests](manifests.md) for the fields that drive validation.

## report

Print a previously written `conversion_report.json` from an artifact directory. Reads
`<artifact-dir>/conversion_report.json` and prints it to stdout. If the file does not
exist, it logs an error.

```bash
mlx-port report --artifact-dir artifacts/synthetic_tiny
```

| Flag | Meaning |
| --- | --- |
| `--artifact-dir <dir>` | Directory containing `conversion_report.json` (typically the manifest's `target.output_dir`). |

This is convenient for piping the JSON into `jq` or for confirming a run completed:

```bash
mlx-port report --artifact-dir artifacts/synthetic_tiny | jq '.validation.logits_parity'
```

## Notes

- All conversion subcommands print stage logs to stdout/stderr via the pipeline; the
  CLI uses `print` for stable, parseable lines such as the `inspect` summary.
- The same subcommands are what the Studio runs in an isolated subprocess. The mapping
  of UI commands to CLI subcommands lives in `api/app/routers/jobs.py`; notably
  `validate` is mapped to `convert-and-validate` because the CLI's `validate` is a no-op.
