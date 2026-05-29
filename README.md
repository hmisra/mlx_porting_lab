# mlx-porting-lab

**A high-quality, testable framework for porting PyTorch / NVIDIA / Hugging Face models to Apple MLX — with a web Studio for running and tracking conversions.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/hmisra/mlx_porting_lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hmisra/mlx_porting_lab/actions/workflows/ci.yml)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](./CONTRIBUTING.md)

---

## What is this?

`mlx-porting-lab` is a **framework for building model-porting pipelines** to [Apple MLX](https://github.com/ml-explore/mlx) — not a one-click "convert any model" button. It gives you a clean, manifest-driven structure, pluggable adapters, and real numerical parity validation so you can port models with confidence and keep the work maintainable.

For standard Hugging Face architectures (Llama, Qwen, Mistral, …) conversion is nearly effortless via the `hf_mlx_lm` adapter, which delegates to the official `mlx-lm` converter. For custom architectures, you write a small adapter; the framework handles the plumbing (weight loading, key remapping, validation, reporting). See the honest, per-model-class assessment in [COVERAGE.md](./COVERAGE.md).

It ships with a **Studio**: a FastAPI backend and a Next.js web UI for browsing adapters, building manifests, launching conversions, and watching live logs.

### Platform note

MLX targets **Apple Silicon / Metal**. Real conversions run natively on an Apple-Silicon Mac. The Docker images build and run the full Studio (UI + API + adapter/manifest/job management), but MLX *compute* inside a Linux container is not supported by the upstream MLX CPU backend — such jobs fail cleanly with a clear message. **Run real conversions natively on Apple Silicon; use Docker for the Studio and the control plane.** See [docs/deployment.md](./docs/deployment.md).

---

## Quick start

### Option A — CLI (native, for real conversions)

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Convert a standard Hugging Face model (lowest effort path)
mlx-port convert-and-validate --manifest examples/manifests/qwen2_0_5b.yaml

# Or run the deterministic reference conversion (no download required)
mlx-port convert-and-validate --manifest examples/manifests/synthetic_tiny.yaml
```

Outputs (the converted `model.safetensors` and a `conversion_report.{json,md}`) are written under `artifacts/<model_id>/`.

### Option B — Studio (web UI)

```bash
# Native (recommended on Apple Silicon — conversions actually run)
./run-dev.sh

# Or with Docker (Studio / UI; conversions should be run natively)
docker compose up --build
```

- Studio UI → http://localhost:3000
- API + interactive docs → http://localhost:8000/docs

---

## Features

- **Manifest-driven conversions.** Describe a port in a small YAML file ([reference](./docs/manifests.md)); the pipeline does the rest.
- **Pluggable adapters** with an honest effort gradient — from "delegate to `mlx-lm`" to fully custom ports.
- **Real parity validation.** Compares source vs. MLX logits (max-abs-error + cosine similarity) and writes a conversion report.
- **A reusable HiDream port** (`hidream` adapter + package) as a worked example of a complex, multi-component conversion.
- **Studio web app** — adapter gallery, a structured manifest editor, a jobs console with streaming logs, and a HiDream playground.
- **Tested and linted** — a CPU-only test suite runs in CI across macOS and Linux; a parity suite runs on Apple Silicon.

---

## Adapters

| Adapter | Effort | Use it for |
|---|---|---|
| `hf_mlx_lm` | Very low | Standard HF models already supported by `mlx-lm` (Llama, Qwen, Mistral, …). Try this first. |
| `synthetic_tiny` | Reference | The worked reference implementation with full parity validation. Use it as the template for a custom adapter. |
| `hidream` | High | HiDream-O1 diffusion-in-LLM image models. Requires the `[hidream]` extra. |
| `personaplex` | Not implemented | Placeholder for the gated NVIDIA model; manifest/inspection only. |

How to write your own adapter: [docs/adapters.md](./docs/adapters.md).

---

## Architecture

Three components live in one repository:

- `src/mlx_porting_lab/` — the core library and the `mlx-port` CLI.
- `api/` — the FastAPI Studio backend (wraps the library; runs each conversion in an isolated subprocess).
- `frontend/` — the Next.js 15 Studio UI.

A YAML **manifest** selects an **adapter**; the conversion **pipeline** runs `inspect → build_target_model → load_source_weights → convert_weights → load_target_weights → validate` and always writes a report. Full details, including a diagram and the adapter interface, are in [docs/architecture.md](./docs/architecture.md).

---

## Studio

The web Studio provides an Overview, an adapter gallery, a manifest-building Conversion wizard, a Jobs console with live log streaming, and a HiDream playground.

<!-- Maintainer: add a screenshot at docs/assets/studio.png and it will render below. -->
![mlx-porting-lab Studio](./docs/assets/studio.png)

Running and configuring it: [docs/studio.md](./docs/studio.md) and [docs/deployment.md](./docs/deployment.md).

---

## Documentation

- [Getting started](./docs/getting-started.md)
- [Architecture](./docs/architecture.md)
- [Manifest reference](./docs/manifests.md)
- [Adapters & writing your own](./docs/adapters.md)
- [CLI reference](./docs/cli.md)
- [Studio (web UI + API)](./docs/studio.md)
- [Deployment (Docker & native)](./docs/deployment.md)
- [Troubleshooting](./docs/troubleshooting.md)
- [Coverage assessment](./COVERAGE.md)

---

## Development

```bash
make setup        # create the venv and install with dev extras
make test         # run the CPU-only test suite
make lint         # ruff check
make studio       # run the Studio locally
```

Running a single test, the parity suite, and more: [CONTRIBUTING.md](./CONTRIBUTING.md).

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](./CONTRIBUTING.md) and the [Code of Conduct](./CODE_OF_CONDUCT.md). Security reports: [SECURITY.md](./SECURITY.md).

## License

Distributed under the terms of the **GNU General Public License v3.0 or later**. See [LICENSE](./LICENSE).

## Acknowledgements

Built on the work of the [MLX](https://github.com/ml-explore/mlx), [`mlx-lm`](https://github.com/ml-explore/mlx-lm), and [`mlx-vlm`](https://github.com/Blaizzy/mlx-vlm) projects.
