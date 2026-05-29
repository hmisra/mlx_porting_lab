# Troubleshooting

Common failures and how to resolve them. If your problem is platform-related, read the
[Linux CPU MLX limitation](deployment.md#linux-cpu-mlx-limitation) first; MLX targets
Apple Silicon and most surprises trace back to running MLX compute somewhere it cannot.

## `libmlx.so` / MLX fails to import on Linux

Symptom: an import error mentioning that `mlx` failed to import, raised from modules such
as `key_mapping.py`, `parity.py`, or the synthetic/HiDream adapters. The error text
points you at the fix directly:

```
mlx failed to import (...). On Linux install 'mlx[cpu]' (provides libmlx.so);
on Apple Silicon plain 'mlx' is correct.
```

Fix:

- On Linux, install the CPU build, which ships `libmlx.so`:

  ```bash
  uv pip install 'mlx[cpu]'
  ```

- On Apple Silicon, plain `mlx` is correct:

  ```bash
  uv pip install mlx
  ```

Installing `mlx[cpu]` lets the import succeed and the CLI surface and lightweight tests
run on Linux. It does not make real MLX compute work in the slim Docker image; see the
next item.

## Docker conversion g++/JIT failure on Linux

Symptom: a job submitted through the Studio (or a CLI conversion run inside a Linux
container) ends as `failed` with logs about kernel compilation, a missing or failing
`g++`, or a JIT error, even though the API stayed up and the UI works.

This is expected. In the slim Linux image, MLX's CPU backend cannot compile its kernels,
so any job that does real MLX work fails. Because each conversion runs in an isolated
subprocess, the failure is contained: you get a clean `failed` status with captured logs
instead of the API going down. On non-Darwin hosts the log also notes that real
conversions should run natively.

Fix: run real conversions natively on Apple Silicon.

```bash
./run-dev.sh
# or, for the CLI directly:
mlx-port convert-and-validate --manifest examples/manifests/synthetic_tiny.yaml
```

Use Docker for the control plane (adapters, manifest validation, exercising the API and
UI), not for MLX compute on Linux.

## Ports already in use (8000 / 3000)

Symptom: the API or frontend fails to bind, with an "address already in use" error on
port 8000 (API) or 3000 (frontend).

Fix: find and stop whatever holds the port, or run on a different one.

```bash
# See what is on the port (macOS / Linux)
lsof -i :8000
lsof -i :3000

# Run the API on a different port
PYTHONPATH=. uvicorn api.app.main:app --reload --port 8010
```

If you change the API port, the frontend must point at the new URL via
`NEXT_PUBLIC_API_URL` (a build-time value; see
[Deployment](deployment.md#next_public_api_url-is-a-build-arg)). When using Docker,
change the host side of the `ports` mapping in compose if the host port is taken.

## Frontend renders unstyled

Symptom: the frontend loads but appears unstyled (plain HTML, no layout). This is almost
always a Tailwind/PostCSS pipeline problem: the CSS is not being processed, so utility
classes have no effect.

Fix:

- Reinstall frontend dependencies and rebuild, so the Tailwind/PostCSS toolchain is
  present:

  ```bash
  cd frontend
  npm install
  npm run dev
  ```

- Confirm the Tailwind and PostCSS config files exist in `frontend/` and that the global
  stylesheet (which pulls in Tailwind's layers) is imported by the App Router root
  layout. A missing PostCSS config or an unimported global stylesheet produces exactly
  this "no styles" symptom.
- In Docker, the dev overlay keeps `node_modules` inside the container via an anonymous
  volume; if you previously ran with a stale image, rebuild with `--build`.

## API offline banner in the UI

Symptom: the frontend shows an "API offline" (or similar) banner and cannot load
adapters or submit jobs.

Fix:

- Confirm the API is up:

  ```bash
  curl http://localhost:8000/api/health
  # {"status":"ok","service":"mlx-porting-lab-studio-api"}
  ```

- Confirm the frontend is pointed at the right API URL. `NEXT_PUBLIC_API_URL` is baked at
  build time and defaults to `http://localhost:8000`; if you serve the API elsewhere,
  rebuild the frontend with the correct value (see
  [Deployment](deployment.md#next_public_api_url-is-a-build-arg)).
- The API allows CORS only from `http://localhost:3000` and `http://127.0.0.1:3000`. If
  you serve the frontend from a different origin, browser requests will be blocked; align
  origins or adjust the CORS configuration in `api/app/main.py`.

## Gated Hugging Face models

Symptom: a conversion of a gated repo (for example `nvidia/personaplex-7b-v1`) fails with
an authorization or access error during download.

Fix:

- Log in to Hugging Face and accept the model's license on its page:

  ```bash
  huggingface-cli login
  ```

- For the `convert` subcommand, opt in with `--allow-gated`:

  ```bash
  mlx-port convert --manifest examples/manifests/personaplex_7b_v1.yaml --allow-gated
  ```

Note that PersonaPlex itself is a placeholder adapter (mocked data, no real port); see
[Adapters](adapters.md#personaplex-not-implemented). The login and `--allow-gated`
guidance applies to any gated repo you convert through an adapter that actually
downloads weights, such as `hf_mlx_lm` or `hidream`.

## Still stuck

- Reproduce with the CLI to isolate the Studio from the library: run the same manifest
  with `mlx-port convert-and-validate --manifest <file>` and read the stage logs and the
  `conversion_report.json`.
- Run the lightweight tests to confirm the install is intact (see
  [Getting started](getting-started.md#verify-the-install)).
- Check [COVERAGE.md](../COVERAGE.md) for what is implemented versus stubbed; some
  behavior (PersonaPlex, the generation endpoint) is intentionally not complete.
