# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-05-29

Initial public release.

### Added

- **Core porting framework**: a manifest-driven (Pydantic `PortManifest`) conversion
  pipeline (`inspect → build_target_model → load_source_weights → convert_weights →
  load_target_weights → validate`) with a pluggable `ModelPortAdapter` interface and a
  rule-based weight `key_mapping` engine (including QKV splitting for
  `nn.MultiheadAttention`).
- **`mlx-port` CLI** with `inspect`, `convert`, `convert-and-validate`, and `report`.
- **Four adapters** spanning the effort gradient: `hf_mlx_lm` (delegates to `mlx-lm`),
  `synthetic_tiny` (reference implementation with full parity validation), `hidream`
  (HiDream-O1 image model, backed by a reusable `hidream` package and the `[hidream]`
  extra), and `personaplex` (placeholder).
- **Parity validation** comparing source vs. MLX logits (max-abs-error and cosine
  similarity) with per-manifest tolerances, plus JSON/Markdown conversion reports.
- **Studio**: a FastAPI backend (adapters, manifests, jobs with streaming logs,
  HiDream generation stub) and a Next.js web UI (overview, adapter gallery, manifest
  editor, jobs console, HiDream playground).
- **Deployment**: Docker Compose (production and hot-reload development) and a native
  `run-dev.sh`; CI across macOS and Linux on Python 3.10–3.12.
- **Documentation** under `docs/` plus a coverage assessment and UI design notes.

### Notes

- Real model conversions run on Apple Silicon. The Docker images run the full Studio,
  but MLX compute inside a Linux container is not supported by the upstream MLX CPU
  backend; such jobs fail with a clear message while the API stays available.

[Unreleased]: https://github.com/hmisra/mlx_porting_lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hmisra/mlx_porting_lab/releases/tag/v0.1.0
