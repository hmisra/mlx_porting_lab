# Contributing to mlx-porting-lab

Thanks for your interest in improving the project. This guide covers the development setup, the test and lint workflow, and conventions for changes.

By participating you agree to abide by the [Code of Conduct](./CODE_OF_CONDUCT.md).

## Development environment

The project targets Python 3.10–3.12 and uses [uv](https://github.com/astral-sh/uv).

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Optional extras:

```bash
uv pip install -e ".[hidream]"   # mlx-vlm, huggingface_hub, pillow for the HiDream adapter
```

A `Makefile` wraps the common commands (`make setup`, `make lint`, `make format`, `make test`, `make test-parity`, `make studio`). Run `make help` to list them.

> MLX runs on Apple Silicon. The full conversion/parity path requires an Apple-Silicon Mac. The CPU-only tests below run anywhere.

## Tests

Tests are split by whether they need the MLX runtime.

**Lightweight (no MLX — runs on macOS and Linux, matches CI):**

```bash
python -m pytest tests/test_manifest.py tests/test_key_mapping.py tests/test_cli_smoke.py \
  tests/test_parity_math.py tests/test_optional_personaplex_manifest.py tests/test_hidream_helpers.py -q
```

**Parity (needs Apple Silicon + MLX):**

```bash
python -m pytest tests/test_synthetic_tiny_conversion.py -q
```

**A single test or test function:**

```bash
pytest tests/test_manifest.py -v
pytest tests/test_key_mapping.py::test_split_qkv_weight_and_bias -v
```

Please add tests for new behavior. Keep MLX-dependent tests guarded with `@pytest.mark.skipif(not is_mlx_available())` so the CPU suite stays green on Linux.

## Linting and formatting

`ruff` is the linter and formatter (configured in `pyproject.toml`, line length 100). CI enforces both:

```bash
ruff check .
ruff format --check .
```

A `pre-commit` configuration is provided:

```bash
pre-commit install
pre-commit run --all-files
```

## Running the Studio locally

```bash
./run-dev.sh        # API on :8000, frontend on :3000
```

Frontend development details are in [frontend/README.md](./frontend/README.md); the API and its endpoints are documented in [docs/studio.md](./docs/studio.md).

## Adding an adapter

The cleanest way to support a new model family is a custom adapter. Use `src/mlx_porting_lab/adapters/synthetic_tiny.py` as the worked template and follow the step-by-step guide in [docs/adapters.md](./docs/adapters.md). New adapters are registered in `get_adapter()` in `src/mlx_porting_lab/cli.py`.

## Pull requests

- Branch from `main`; keep PRs focused and reasonably small.
- Run `ruff check .`, `ruff format --check .`, and the lightweight test suite before opening a PR. If your change affects the conversion path, run the parity test on Apple Silicon.
- Update the relevant docs and add a `CHANGELOG.md` entry under "Unreleased".
- Do not commit large or generated artifacts (model weights, `artifacts/*`, archives). These are gitignored; keep them out of the history.
- Write clear, conventional commit messages (e.g. `fix(api): return 404 for unknown jobs`).

### Developer Certificate of Origin

By contributing, you certify that you wrote the code or have the right to submit it under the project's license. Sign off your commits:

```bash
git commit -s -m "your message"
```

## Reporting bugs and requesting features

Use the issue templates under [.github/ISSUE_TEMPLATE](./.github/ISSUE_TEMPLATE). For security issues, follow [SECURITY.md](./SECURITY.md) instead of opening a public issue.
