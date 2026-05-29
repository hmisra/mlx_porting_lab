# Studio

The Studio is the web control plane for mlx-porting-lab: a FastAPI backend (`api/`) and
a Next.js 15 App Router frontend (`frontend/`). It lets you browse adapters, validate
manifests, launch conversions, and watch their logs stream in real time, all over the
same library the CLI uses.

Platform note: the Studio is a control plane. Real MLX conversions run natively on
Apple Silicon. The containers build and the UI works on Linux, but MLX compute inside a
Linux container currently fails and such jobs end as a clean `failed` with a clear
message. See [Deployment](deployment.md) for the container details.

## Running the Studio

### Native (recommended for real conversions)

From the repository root:

```bash
./run-dev.sh
```

This starts the API on port 8000 (interactive docs at `http://localhost:8000/docs`) and
the frontend on port 3000 (`http://localhost:3000`). Health check:

```bash
curl http://localhost:8000/api/health
# {"status":"ok","service":"mlx-porting-lab-studio-api"}
```

### Docker

```bash
docker compose up --build
```

Or the development overlay with hot reload:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

The frontend reads `NEXT_PUBLIC_API_URL` (baked at build time, default
`http://localhost:8000`). See [Deployment](deployment.md) for build args, the artifacts
bind mount, and `MLX_LAB_ROOT`.

## Views

The frontend (planned and described in [UI_DESIGN.md](../UI_DESIGN.md)) is organized
around these views, each backed by the API endpoints below:

- **Overview** — health and a summary of recent jobs. Backed by `GET /api/health` and
  `GET /api/jobs/`.
- **Adapters** — the four adapters with display names, descriptions, effort labels, and
  recommended use. Backed by `GET /api/adapters/` and `GET /api/adapters/{name}`.
- **Conversion wizard** — pick a template, edit the manifest, validate it, and submit a
  job. Backed by `GET /api/manifests/templates`, `POST /api/manifests/validate`, and
  `POST /api/jobs/`.
- **Jobs console** — list of jobs and a live log view for a selected job. Backed by
  `GET /api/jobs/`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/logs`, and the WebSocket
  `WS /api/jobs/ws/{id}` for streaming.
- **HiDream playground** — a prompt-to-image panel for HiDream models. Backed by
  `POST /api/generation/hidream`, which is currently a stub (see below).

## API reference

Base URL defaults to `http://localhost:8000`. All endpoints are under `/api` except the
root (`GET /`). Interactive docs are served at `/docs`.

### Health and root

| Method | Path | Description | Response |
| --- | --- | --- | --- |
| GET | `/api/health` | Liveness probe. | `{"status": "ok", "service": "mlx-porting-lab-studio-api"}` |
| GET | `/` | Service banner. | `{"message": ..., "docs": "/docs", "health": "/api/health"}` |

### Adapters

| Method | Path | Description | Notes |
| --- | --- | --- | --- |
| GET | `/api/adapters/` | List all supported adapters with effort guidance. | Returns name, display_name, description, effort, recommended_for. |
| GET | `/api/adapters/{adapter_name}` | Details for one adapter. | `404` if the name is unknown. |

### Manifests

| Method | Path | Description | Body / Response |
| --- | --- | --- | --- |
| POST | `/api/manifests/validate` | Validate a manifest with the `PortManifest` model. | Body `{ "content": { ...manifest... } }`. Returns `{"valid": true, "model_id", "adapter"}` or `{"valid": false, "error"}`. |
| GET | `/api/manifests/templates` | List example manifests usable as templates. | Returns name, adapter, and file path for the bundled examples. |

### Jobs

| Method | Path | Description | Notes |
| --- | --- | --- | --- |
| POST | `/api/jobs/` | Create and start a conversion job. | Body `{ "manifest": { ... }, "command": "convert-and-validate" }`. Returns `{"job_id", "status"}` with HTTP `201`. |
| GET | `/api/jobs/` | List all jobs. | In-memory; cleared on restart. |
| GET | `/api/jobs/{job_id}` | Job details including its logs. | `404` if unknown. |
| GET | `/api/jobs/{job_id}/logs` | Just the log lines for a job. | `404` if unknown. |
| WS | `/api/jobs/ws/{job_id}` | Stream logs in real time. | On connect, replays historical logs, then pushes new lines as they arrive. |

`command` accepts `convert-and-validate` (default), `convert`, `inspect`, or `validate`.
Note that `validate` is mapped server-side to `convert-and-validate`, because the CLI's
`validate` subcommand is a no-op. Each job runs `python -m mlx_porting_lab.cli` in an
isolated subprocess; its stdout/stderr stream into the job log. Job state moves through
`queued` -> `running` -> `succeeded` or `failed`. A failed job records the exit code,
and on non-Darwin hosts adds a note that real conversions should run natively on Apple
Silicon.

Example: create a job and follow it.

```bash
# Create a job
curl -s -X POST http://localhost:8000/api/jobs/ \
  -H 'Content-Type: application/json' \
  -d '{
        "command": "convert-and-validate",
        "manifest": {
          "model_id": "synthetic_tiny",
          "adapter": "synthetic_tiny",
          "source": {"local": true},
          "target": {"output_dir": "artifacts/synthetic_tiny", "dtype": "fp32"},
          "validation": {"strict_load": true, "parity": {"enabled": true}}
        }
      }'
# -> {"job_id":"<uuid>","status":"queued"}

# Poll status + logs
curl -s http://localhost:8000/api/jobs/<uuid> | jq '.status'
curl -s http://localhost:8000/api/jobs/<uuid>/logs | jq '.logs'
```

To stream logs over WebSocket, connect to `ws://localhost:8000/api/jobs/ws/<uuid>`; the
server first replays the existing log lines, then sends each new line as it is produced.

### Generation (HiDream)

| Method | Path | Description | Notes |
| --- | --- | --- | --- |
| POST | `/api/generation/hidream` | Trigger a HiDream image generation. | Stub. Body `{ "model_path", "prompt", "width", "height", "num_steps" }`. Returns `{"job_id", "status": "queued", "implemented": false, "message", "prompt"}`. |

This endpoint acknowledges the request and returns a placeholder response; it does not
load a model or produce an image yet. Real HiDream generation runs through the conversion
pipeline's smoke validation on Apple Silicon (see [Adapters](adapters.md#hidream-high-effort)).

## Persistence and limits (MVP)

Jobs, logs, and WebSocket connections are held in module-level in-memory dictionaries.
There is no database, and restarting the API clears all job history. The router itself
flags Celery/RQ + Redis/Postgres as the production path. CORS is configured for
`http://localhost:3000` and `http://127.0.0.1:3000` for local development.
