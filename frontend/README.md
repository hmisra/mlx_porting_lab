# MLX Porting Studio (frontend)

The web front end for mlx-porting-lab. It is the control plane for the porting
pipeline: browse adapters, validate and submit conversion manifests, watch jobs
stream their logs, and exercise the HiDream generation stub. All real work
happens in the Studio API; this app only renders state and drives that API.

Built with Next.js 15 (App Router) and React 18, styled with Tailwind CSS v3,
icons from `lucide-react`, and toasts from `sonner`.

## Prerequisites

- Node.js 18.18+ (or 20+)
- A running Studio API. By default the app talks to `http://localhost:8000`.
  Start the API from the repo root with `./run-dev.sh` (API on `:8000`,
  frontend on `:3000`), or run it on its own.

## Development

```bash
npm install
npm run dev      # serves on http://localhost:3000
```

The dev server proxies nothing; it calls the API directly from the browser, so
make sure the API is reachable and CORS-permitted at whatever URL you point it
at (see below).

## Build and run

```bash
npm run build    # production build
npm run start    # serve the production build
npm run lint     # next lint
```

## Configuration

The single environment variable is `NEXT_PUBLIC_API_URL`, the base URL of the
Studio API. It defaults to `http://localhost:8000`.

Because it is a `NEXT_PUBLIC_*` variable, it is **baked in at build time**, not
read at runtime. In Docker the value must be supplied as a build arg/env when
the image is built; changing it afterward requires a rebuild. For local
development, set it before `npm run dev` or `npm run build`:

```bash
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

## Project layout

- `app/` — App Router entry points. `layout.tsx` is the root shell,
  `page.tsx` is the single-page Studio view that switches between sections,
  `globals.css` holds the Tailwind layers.
- `components/` — feature views: `AdapterGallery`, `ConversionWizard`,
  `JobsDashboard`, `HiDreamPlayground`, and `BackendStatusBanner`. Shared
  primitives live in `components/ui/` (`StatusBadge`, `Skeleton`).
- `hooks/` — React hooks. `useBackendHealth` polls `/api/health` and backs the
  connection banner.
- `lib/api.ts` — the typed client for the Studio API. Collection routes use
  trailing slashes to avoid FastAPI 307 redirects, and the `PortManifest`
  types mirror the backend Pydantic schema.

## How it talks to the API

`lib/api.ts` is the only place that knows about the backend. It covers the
adapter catalog, manifest templates and validation, job creation/listing/detail,
job log streaming over WebSocket (`/api/jobs/ws/{id}`), and the HiDream
generation endpoint. Add new API calls there so types and error handling stay
in one place.

Relevant endpoints: `GET /api/health`, `GET /api/adapters/`,
`GET /api/manifests/templates`, `POST /api/manifests/validate`,
`POST /api/jobs/`, `GET /api/jobs/`, `GET /api/jobs/{id}`,
`GET /api/jobs/{id}/logs`, `WS /api/jobs/ws/{id}`,
`POST /api/generation/hidream`.

## Notes

MLX runs on Apple Silicon. The Studio UI works the same whether the API runs
natively or in Docker, but conversion jobs that need MLX compute will only
complete on Apple Silicon; in a Linux container such jobs fail gracefully with
a clear status and message while the API stays up.
