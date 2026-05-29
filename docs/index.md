# mlx-porting-lab documentation

mlx-porting-lab is a framework and a web "Studio" for porting PyTorch, NVIDIA, and
Hugging Face models to [Apple MLX](https://github.com/ml-explore/mlx). It gives you
a declarative conversion model (a YAML manifest selects an adapter), a small set of
reference adapters spanning a range of effort levels, a CLI (`mlx-port`), and a
FastAPI + Next.js control plane for running and inspecting conversions from a browser.

MLX targets Apple Silicon / Metal. Real conversions run natively on Apple Silicon.
The Studio (API + frontend) also runs in Docker as a control plane, but actual MLX
compute inside a Linux container currently fails to compile its kernels, so use Docker
for the UI and run real conversions natively. See the platform notes throughout these
docs for specifics.

## Where to start

If you have never run a conversion, read [Getting started](getting-started.md). It
walks the synthetic reference model end to end and then a real Hugging Face model.

## Table of contents

- [Getting started](getting-started.md) — prerequisites, native install with `uv`,
  your first conversion (synthetic reference) and a real Hugging Face model.
- [Architecture](architecture.md) — the three deployables, the manifest to adapter to
  pipeline flow, the `ModelPortAdapter` interface, key-mapping transforms, and how the
  Studio API wraps the library.
- [Manifests](manifests.md) — complete `PortManifest` field reference with annotated
  YAML examples per adapter.
- [Adapters](adapters.md) — the four adapters and the effort gradient, plus a
  step-by-step guide to writing your own adapter using the synthetic reference as a
  template, and how parity validation works.
- [CLI reference](cli.md) — every `mlx-port` subcommand with examples and expected
  output.
- [Studio](studio.md) — running the web UI, the views it provides, and a full
  REST/WebSocket API reference.
- [Deployment](deployment.md) — Docker (prod and dev compose), native development,
  environment variables, and the Linux CPU MLX limitation.
- [Troubleshooting](troubleshooting.md) — common failures and their fixes.

## Project documents outside this tree

- [COVERAGE.md](../COVERAGE.md) — honest assessment of what is implemented, validated,
  and still stubbed.
- [UI_DESIGN.md](../UI_DESIGN.md) — the design plan for the Studio frontend.
