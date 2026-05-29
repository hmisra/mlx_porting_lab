# Architecture

This document describes how the pieces fit together: the three deployables, the
conversion pipeline that turns a manifest into a converted model plus a report, the
adapter interface every conversion implements, the key-mapping transforms used to
reshape weights, and how the Studio API wraps the core library.

## The three deployables

The repository ships three things that can run independently:

1. **Core library** — `src/mlx_porting_lab`. Installable Python package with the
   console entry point `mlx-port` (`mlx_porting_lab.cli:main`). This is where the
   manifest model, adapters, and conversion pipeline live. Everything else is a wrapper
   around it.
2. **Studio backend** — `api/`. A FastAPI application (`api.app.main:app`) that exposes
   adapters, manifest templates, manifest validation, and a job runner over REST and
   WebSocket. It runs conversions by spawning the CLI as an isolated subprocess.
3. **Studio frontend** — `frontend/`. A Next.js 15 App Router application that talks to
   the backend. It reads `NEXT_PUBLIC_API_URL` (baked at build time, default
   `http://localhost:8000`).

The library has no dependency on the API or frontend. The API depends on the library.
The frontend depends only on the API over HTTP/WebSocket.

## Manifest to adapter to pipeline

A conversion is declared by a YAML manifest that parses into the Pydantic
`PortManifest` model (`src/mlx_porting_lab/conversion/manifest.py`). The manifest
selects exactly one adapter by name. The CLI maps that name to an adapter instance in
`get_adapter` (`src/mlx_porting_lab/cli.py`), and the pipeline in
`run_conversion_pipeline` (`src/mlx_porting_lab/conversion/convert.py`) drives the
adapter through a fixed sequence of stages.

```mermaid
flowchart TD
    A[YAML manifest] --> B[PortManifest Pydantic model]
    B --> C[get_adapter selects one of four adapters]
    C --> D[run_conversion_pipeline]
    D --> E[1. inspect_source -> SourceInspection]
    E --> F{MLX available and not skipped?}
    F -- yes --> G[2. build_target_model -> MLX model]
    F -- no --> H[model is None]
    G --> I[3. load_source_weights]
    H --> I
    I --> J[4. convert_weights -> converted tensors]
    J --> K{model built?}
    K -- yes --> L[5. load_target_weights]
    L --> M[6. validate -> ValidationReport]
    K -- no --> N[validation skipped: MLX runtime unavailable]
    M --> O[write_conversion_report json + md]
    N --> O
    O --> P[artifacts in target.output_dir]
```

Two important behaviors that fall out of this flow:

- **Model build and validation are gated on MLX availability.** If MLX is not importable
  or the caller passed `skip_mlx_runtime=True` (which the CLI does for the plain
  `convert` command), `build_target_model`, `load_target_weights`, and `validate` are
  skipped. The pipeline still runs inspect, convert, and report. When validation is
  skipped, the report records `{"skipped": "MLX runtime unavailable"}`.
- **The report is always written.** `write_conversion_report`
  (`src/mlx_porting_lab/validation/reports.py`) writes both `conversion_report.json` and
  `conversion_report.md` into `target.output_dir`, including manifest details, a captured
  environment block (`python`, `platform`, `mlx_available`, `apple_silicon`), the
  inspection summary, and the validation details.

## The ModelPortAdapter interface

Every adapter subclasses `ModelPortAdapter`
(`src/mlx_porting_lab/adapters/base.py`), an ABC with a `name` attribute and six
abstract methods. The pipeline calls them in order:

| Method | Signature | Responsibility |
| --- | --- | --- |
| `inspect_source` | `(manifest) -> SourceInspection` | Report the source tensor count and key names without committing to a full load. |
| `build_target_model` | `(manifest) -> Any` | Construct the empty MLX target model (may return `None` or a lazy wrapper). |
| `load_source_weights` | `(manifest) -> Dict[str, Any]` | Load the source checkpoint into a flat key -> tensor dict. |
| `convert_weights` | `(source_weights, manifest, inspection) -> Dict[str, Any]` | Remap keys and reshape values into the MLX layout; usually also persists the result. |
| `load_target_weights` | `(model, converted_weights, strict) -> None` | Populate the target model with the converted weights. |
| `validate` | `(manifest, model, converted_weights) -> ValidationReport` | Run parity and/or smoke checks and return a structured result. |

Two small value objects travel through the pipeline, both defined in `base.py`:

- `SourceInspection(num_source_tensors: int, keys: list[str])` — returned by
  `inspect_source` and summarized in the report.
- `ValidationReport(passed: bool, details: Dict[str, Any])` — returned by `validate`.
  Its `details` dict is merged into the report's `validation` block verbatim, so the
  shape of `details` is what shows up in `conversion_report.json`.

The four concrete adapters and a step-by-step guide to writing your own are in
[Adapters](adapters.md).

## Key-mapping transforms

`convert_weights` typically rewrites source keys to target keys and reshapes tensor
values. The synthetic adapter does this declaratively with a list of rules applied by
`apply_key_map` (`src/mlx_porting_lab/conversion/key_mapping.py`). Each rule is a dict:

```python
{"source": "layers.{i}.attn.in_proj_weight",
 "target": "layers.{i}.attn.",
 "transform": "split_qkv_weight"}
```

- `source` is a pattern. `{i}` becomes a numeric capture group, and the pattern is
  anchored at the end, so `layers.{i}.norm1.weight` matches `layers.0.norm1.weight`.
- `target` is a template. Captured groups (such as `{i}`) are substituted with `format`.
- `transform` names a function in the `TRANSFORMS` registry. It defaults to `identity`.

The available transforms:

| Transform | Behavior | Cardinality |
| --- | --- | --- |
| `identity` | Returns the tensor unchanged. | 1 -> 1 |
| `transpose` | Swaps the last two axes (`w.transpose(-1, -2)`). | 1 -> 1 |
| `squeeze` | Removes size-1 dimensions (`np.squeeze`). | 1 -> 1 |
| `squeeze_alpha` | Alias of `squeeze`, used for `alpha`-style scalar/near-scalar params. | 1 -> 1 |
| `split_qkv_weight` | Splits a stacked QKV weight along axis 0 into `query_proj.weight`, `key_proj.weight`, `value_proj.weight`. | 1 -> 3 |
| `split_qkv_bias` | Splits a stacked QKV bias along axis 0 into `query_proj.bias`, `key_proj.bias`, `value_proj.bias`. | 1 -> 3 |

The split transforms are the only ones that fan out. When a transform returns a dict
(as the two `split_qkv_*` transforms do), `apply_key_map` concatenates the `target`
template with each returned sub-key. That is why the synthetic rule uses a target that
ends in a dot (`layers.{i}.attn.`): the result keys become
`layers.0.attn.query_proj.weight` and so on. A single stacked PyTorch QKV tensor
therefore expands into three MLX tensors, which is why the converted-tensor count is
higher than the inspected count for the synthetic model.

Not every adapter uses `apply_key_map`. The HiDream adapter has its own dedicated
remapping (`remap_hf_to_mlx` in `src/mlx_porting_lab/hidream/model.py`) plus optional
quantization; PersonaPlex does a few inline string substitutions. The declarative
rule list is the reference pattern for new custom adapters.

## How the Studio API wraps the library

The FastAPI app (`api/app/main.py`) mounts four routers under `/api`: `adapters`,
`manifests`, `jobs`, and `generation`. The interesting one is `jobs`
(`api/app/routers/jobs.py`), which runs conversions. Two design points matter:

- **Subprocess isolation.** A job does not call the pipeline in-process. It writes the
  resolved manifest to a temporary JSON file (JSON is valid YAML, so the CLI loader
  accepts it) and spawns `python -m mlx_porting_lab.cli <command> --manifest <path>`
  with `asyncio.create_subprocess_exec`. The argument-list form (no shell) means there
  is no shell-injection surface. Because the conversion runs in its own process, a
  native crash in the MLX backend (for example the Linux CPU kernel JIT) becomes a
  clean `failed` job with captured logs instead of taking the API down. The subprocess
  stdout/stderr is streamed line by line into the job log and broadcast to any connected
  WebSocket clients.
- **In-memory store (MVP).** Jobs and their logs live in module-level dicts (`jobs`,
  `job_logs`, `active_connections`). There is no database; restarting the API clears the
  history. The router notes this and points at Celery/RQ + Redis/Postgres as the
  production path.

The API also resolves a relative `target.output_dir` against `MLX_LAB_ROOT` (or the
current working directory) so artifacts land in a predictable place regardless of the
subprocess working directory. The command names the UI sends are mapped to real CLI
subcommands; notably `validate` is routed to `convert-and-validate` because the CLI's
`validate` subcommand is a no-op.

See [Studio](studio.md) for the full endpoint reference and [Deployment](deployment.md)
for how the containers are wired.
