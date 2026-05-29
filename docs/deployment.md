# Deployment

This document covers running the Studio in Docker and natively, the environment
variables that matter, and the one platform limitation you need to understand before you
deploy: MLX compute inside a Linux container.

Read the [Linux CPU MLX limitation](#linux-cpu-mlx-limitation) section before deciding
where to run real conversions.

## Docker

The Studio ships two compose files. The base file
(`docker-compose.yml`) is the production/default build; the dev overlay
(`docker-compose.dev.yml`) adds hot reload and bind mounts.

### Production / default

```bash
docker compose up --build
```

This builds two services from the repository root:

- **api** — built from `api/Dockerfile` (`target: production`), published on host port
  `8000`. It mounts `./artifacts` into the container at `/app/artifacts` so converted
  models and reports persist on the host. It sets `ENVIRONMENT=production` and restarts
  unless stopped.
- **frontend** — built from `frontend/Dockerfile` (`target: production`), published on
  host port `3000`. It depends on the api becoming healthy before it starts.

The api service has a healthcheck that polls `GET /api/health` with Python's stdlib
`urllib` (the slim base image has no `curl`):

```
interval: 30s, timeout: 10s, retries: 5, start_period: 30s
```

The frontend uses `depends_on: { api: { condition: service_healthy } }`, so it waits for
that healthcheck to pass.

### Development overlay

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

The overlay switches both images to their `development` target and adds:

- **api** — bind-mounts the repo at `/app`, sets `PYTHONPATH=/app` and
  `ENVIRONMENT=development`, and runs `uvicorn api.app.main:app --reload` for hot reload.
- **frontend** — bind-mounts `./frontend` (with an anonymous volume on
  `/app/node_modules` so host modules do not leak in), sets `NODE_ENV=development`, and
  runs `npm run dev`.

### `NEXT_PUBLIC_API_URL` is a build arg

The frontend reads `NEXT_PUBLIC_API_URL`, and `NEXT_PUBLIC_*` values are baked into the
bundle at build time. The browser runs on the host, so this must point at a host-visible
address, not the in-network `api` service name. The base compose passes it as a build
arg:

```yaml
frontend:
  build:
    args:
      NEXT_PUBLIC_API_URL: http://localhost:8000
```

If you serve the Studio from another origin, set this build arg to the URL the browser
will use to reach the API and rebuild the frontend image. Changing it at runtime has no
effect because it is already compiled in.

### Artifacts bind mount and `MLX_LAB_ROOT`

The api service bind-mounts `./artifacts` to `/app/artifacts`, so every conversion's
output directory and report are available on the host after the job finishes. Manifests
in the examples use `output_dir: artifacts/<name>`, which lands inside that mount.

`MLX_LAB_ROOT` controls where relative `target.output_dir` values are resolved. The jobs
router (`api/app/routers/jobs.py`) joins a relative output dir onto
`MLX_LAB_ROOT` (defaulting to the process working directory) and passes the value
through to the subprocess. Set `MLX_LAB_ROOT` to the container's app root (matching the
artifacts mount) so outputs land in the mounted directory regardless of the subprocess
working directory.

## Native

For real conversions, run natively on Apple Silicon. The helper script starts both
services:

```bash
./run-dev.sh
```

What it does:

1. Creates `.venv` with `uv` if it is missing.
2. Installs the package plus the API requirements
   (`uv pip install -e . -r api/requirements.txt`).
3. Starts the API with `uvicorn api.app.main:app --reload --port 8000`
   (`PYTHONPATH` set to the repo root).
4. Runs `npm install` and `npm run dev` in `frontend/`.
5. Traps `INT`/`TERM` to shut both processes down together.

After it starts: API docs at `http://localhost:8000/docs`, frontend at
`http://localhost:3000`.

To run just the API by hand:

```bash
PYTHONPATH=. uvicorn api.app.main:app --reload --port 8000
```

For the CLI workflow without the Studio, see [Getting started](getting-started.md) and
[CLI reference](cli.md).

## Environment variables

| Variable | Used by | Default | Meaning |
| --- | --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | frontend (build time) | `http://localhost:8000` | Base URL the browser uses to reach the API. Baked into the bundle; set as a build arg. |
| `MLX_LAB_ROOT` | api (jobs router) | process working dir | Base directory for resolving relative `target.output_dir` values. Point at the artifacts mount root. |
| `ENVIRONMENT` | api (compose) | `production` / `development` | Selects the compose build target's environment. |
| `NODE_ENV` | frontend (compose) | `production` / `development` | Standard Node environment flag. |
| `PYTHONUNBUFFERED` | api -> conversion subprocess | `1` (set by the jobs router) | Ensures the subprocess flushes output so logs stream promptly. |

## Linux CPU MLX limitation

State this plainly: MLX targets Apple Silicon / Metal. Real conversions run natively on
Apple Silicon and are verified end to end there.

The Docker images build successfully, the API becomes healthy, and the full Studio UI
works on Linux. What does not work is actual MLX compute inside a Linux container: in the
slim image, MLX's Linux CPU backend cannot compile its kernels, so any job that performs
real MLX work fails.

These failures are handled gracefully. Because each conversion runs in an isolated
subprocess, a backend abort becomes a clean `failed` job with captured logs and a clear
message rather than a crash that takes the API down. The API stays up. On non-Darwin
hosts the failure log includes a note that real conversions should run natively on Apple
Silicon (`./run-dev.sh`).

Use Docker for the Studio control plane (browsing adapters, validating manifests,
exercising the API and UI). Run real conversions natively on Apple Silicon. Do not
expect Docker to perform full MLX conversions on Linux. For the specific error you may
see and how to confirm it, see
[Troubleshooting: Docker conversion JIT failure](troubleshooting.md#docker-conversion-gjit-failure-on-linux).
