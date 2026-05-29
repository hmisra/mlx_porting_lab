# UI Design Plan: mlx-porting-lab Studio
**Inspired by**: Unsloth Studio (and modern ML tooling UX)  
**Goal**: Turn the powerful but CLI/YAML-heavy mlx-porting-lab into a delightful, professional web application.

---

## 1. Vision & Guiding Principles

**Vision**: "The nicest possible interface for porting models to Apple MLX."

**Principles**:
- **Clarity over power** — Make the common cases trivial, the hard cases possible.
- **Respect the underlying complexity** — Don't hide the fact that some ports are hard (especially HiDream-class models).
- **Excellent feedback** — Real-time visibility into long-running conversions and validations.
- **First-class support for hard cases** — HiDream-style models should feel as well supported as standard models.
- **Extensibility** — The UI should make it natural to add new adapters.

---

## 2. Core User Personas

- **ML Engineer** (primary): Wants to quickly port a new model or run batches of conversions.
- **Researcher**: Frequently ports exotic/custom architectures and needs deep visibility + experimentation.
- **ML Platform / MLOps**: Wants reliable job management, auditing, and artifact governance.

---

## 3. Core User Flows (MVP + Full)

### 3.1 Manifest Management (Highest Priority)
- Visual form builder for manifests (much better than raw YAML).
- YAML editor side-by-side (pro users).
- Template gallery (Standard HF, HiDream-style, Minimal Custom, etc.).
- Import from HF repo (auto-suggest adapter + sensible defaults).
- Versioning / history of manifest changes.

### 3.2 Adapter Discovery & Education
- Beautiful adapter browser with:
  - Coverage level (Automatic / Low-effort custom / High-effort custom)
  - Example models
  - Estimated effort
  - Requirements (e.g., `mlx-vlm` for HiDream)
- "Which adapter should I use?" wizard.

### 3.3 Job Launching & Monitoring
- One-click "Convert", "Convert + Validate", "Validate only".
- Real-time log streaming (the #1 quality-of-life feature).
- Progress indicators (especially important for sharded model downloads and quantization).
- Resource estimation before launch (rough disk + time).

### 3.4 Results & Artifacts
- Rich report viewer (conversion_report.md + JSON nicely rendered).
- Visual parity dashboard (charts for max abs error, cosine similarity across layers if possible).
- Artifact browser (safetensors inspector, config viewer).
- **HiDream special treatment**: Direct image generation playground from the UI (prompt → generate → compare multiple runs).

### 3.5 History & Comparison
- All past runs with filtering.
- Side-by-side comparison of two conversion runs (different settings, different adapters).
- "Promote to production" workflow (copy artifacts + metadata).

---

## 4. State-of-the-Art Features (Unsloth-Inspired + Porting Specific)

| Feature                        | Why It Matters for Porting Lab                          | Priority |
|--------------------------------|---------------------------------------------------------|----------|
| Real-time log streaming        | Conversions can take a long time                        | P0 |
| Visual parity analysis         | The core value prop of the lab                          | P0 |
| HiDream Generation Playground  | Unique killer feature for this tool                     | P0 |
| Job queue + cancellation       | Long-running jobs must be manageable                    | P0 |
| HF Hub integration             | Login, gated models, push converted models              | P1 |
| Model card / weight explorer   | Understand what you actually produced                   | P1 |
| Run templates & favorites      | Power users will run similar jobs repeatedly            | P1 |
| Cost/time estimation           | Downloading + quantizing 70B models is expensive        | P2 |
| Diff view between runs         | Extremely useful when debugging a port                  | P2 |
| One-click "reproduce from report" | Critical for reproducibility                         | P2 |

---

## 5. Technical Architecture Recommendations

### Recommended Stack (Balanced & Practical)

**Frontend**:
- **Next.js 15 (App Router) + TypeScript + Tailwind + shadcn/ui**
  - Best-in-class developer experience in 2026.
  - Beautiful components out of the box (matches Unsloth aesthetic).
  - Excellent for real-time features (with tRPC or Server Actions + streaming).

**Backend**:
- **FastAPI** (Python)
  - Natural fit with the existing codebase.
  - Great for long-running jobs + WebSocket support.
  - Easy to expose the existing conversion pipeline.

**Job Management**:
- **Celery + Redis** (or RQ for simplicity in MVP)
  - Or use `asyncio` + background tasks for a lighter start.

**Data**:
- **SQLite** (for MVP) → **PostgreSQL** later.
- Store: Manifests, Jobs, Run history, User preferences.

**Real-time**:
- WebSockets (FastAPI) or Server-Sent Events.

**Authentication** (MVP → Advanced):
- MVP: Simple local password or no auth.
- Later: Hugging Face OAuth (very natural for this domain).

**Storage**:
- Local filesystem by default.
- Optional S3-compatible backend for artifacts.

### Alternative "Quick & Dirty" Options (if speed matters more)
- Gradio (fastest to build, good for HiDream playground).
- Streamlit.
- NiceGUI.

**Recommendation**: Go with **Next.js + FastAPI** for a professional product that can grow.

---

## 6. Data Model (Simplified)

```python
# Core entities
Manifest
Job (status, manifest_id, adapter, logs, started_at, ...)
RunResult (report JSON, artifacts path, parity metrics, ...)
```

---

## 7. MVP Scope (First 4-6 Weeks)

**Must have for MVP**:
- Manifest CRUD (form + YAML editor)
- Adapter browser with honest coverage info
- Launch conversion jobs
- Real-time logs
- View conversion reports + basic artifact browser
- HiDream generation test panel (huge differentiator)
- Basic job history

**Nice to have later**:
- Visual parity charts
- Run comparison
- HF login + push
- Advanced templates

---

## 8. Open Questions & Risks

- How do we handle very long downloads (progress, resumability)?
- Best way to surface "this port will take 40GB and 3 hours"?
- Should the UI be able to run on non-Apple machines (with remote execution to Apple Silicon later)?
- Multi-user vs single-user (local tool vs team tool)?

---

## 9. Implementation Roadmap Suggestion

**Phase 1** (MVP – 4-6 weeks): Core flows + HiDream playground + real-time logs.
**Phase 2**: Polish, visual reports, history & comparison.
**Phase 3**: Advanced features (HF integration, estimation, multi-user, remote execution).

---

**This document is intentionally detailed enough that a senior full-stack engineer (or agent) could begin implementation with relatively few additional questions.**

Would you like me to:
- Expand any section significantly?
- Create a more visual wireframe-style description?
- Start with a tech spike recommendation (e.g., "build the backend job system first")?
- Generate a `README` section or marketing copy for this future UI?

Just say the word. The coverage assessment (`COVERAGE.md`) is already delivered to close your original goal.