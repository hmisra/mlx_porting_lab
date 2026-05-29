"""
Job management for conversion runs.

For the MVP we use an in-memory store + background tasks.
In production this should be backed by Celery/RQ + Redis/Postgres.
"""

import asyncio
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

router = APIRouter()

# In-memory job store (MVP)
jobs: dict[str, dict[str, Any]] = {}
job_logs: dict[str, list[str]] = {}
active_connections: dict[str, list[WebSocket]] = {}

# Event loop captured at job-creation time so executor (worker) threads can
# schedule websocket broadcasts back onto the running loop in a thread-safe way.
_loop: asyncio.AbstractEventLoop | None = None


class JobCreateRequest(BaseModel):
    manifest: dict[str, Any]
    command: str = "convert-and-validate"  # or "convert", "validate", "inspect"


def log_message(job_id: str, message: str):
    """Append a log line and broadcast it to connected websockets.

    Safe to call from either the event-loop thread or an executor (worker)
    thread. Appending to ``job_logs`` is a plain list append (atomic enough for
    the single-job MVP). Websocket sends are scheduled onto the captured loop
    via ``run_coroutine_threadsafe`` so they work no matter which thread we are
    on. Dead sockets are dropped from ``active_connections``.
    """
    timestamped = f"[{datetime.now(timezone.utc).isoformat()}] {message}"
    job_logs.setdefault(job_id, []).append(timestamped)

    # Broadcast to connected clients (if any).
    if job_id in active_connections and _loop is not None:
        # Iterate over a copy so we can prune dead sockets safely.
        for ws in list(active_connections.get(job_id, [])):
            try:
                asyncio.run_coroutine_threadsafe(ws.send_text(timestamped), _loop)
            except Exception:
                # Drop the dead socket instead of silently swallowing.
                try:
                    active_connections[job_id].remove(ws)
                    if not active_connections[job_id]:
                        del active_connections[job_id]
                except (KeyError, ValueError):
                    pass


# Map UI command names to the CLI subcommands that mlx-port actually dispatches.
# (The CLI parses "validate" but does not run it, so route it to the full path.)
_CLI_COMMANDS = {
    "convert-and-validate": "convert-and-validate",
    "convert": "convert",
    "inspect": "inspect",
    "validate": "convert-and-validate",
}


async def run_conversion_job(job_id: str, request: JobCreateRequest):
    """Run a porting job in an isolated subprocess and stream its output.

    The conversion runs as a separate ``python -m mlx_porting_lab.cli`` process
    (spawned with an argument list and no shell, so there is no shell-injection
    surface) rather than in-process. This isolates the API from native crashes
    in the MLX/compute backend (e.g. the Linux CPU kernel JIT): a process abort
    becomes a clean "failed" job with captured logs instead of taking down the
    server. Output (stdout + stderr) streams line-by-line to the job log.
    """
    global _loop
    from mlx_porting_lab.conversion.manifest import PortManifest

    _loop = asyncio.get_running_loop()
    log_message(job_id, "Job started")
    jobs[job_id]["status"] = "running"
    jobs[job_id]["output_dir"] = None

    manifest_path = None
    try:
        # Validate up front (clean failure for a bad manifest) and resolve a
        # relative output_dir under MLX_LAB_ROOT so artifacts don't depend on the
        # subprocess's working directory.
        manifest = PortManifest(**request.manifest)
        base_dir = os.environ.get("MLX_LAB_ROOT", os.getcwd())
        if manifest.target.output_dir and not os.path.isabs(manifest.target.output_dir):
            manifest.target.output_dir = os.path.abspath(
                os.path.join(base_dir, manifest.target.output_dir)
            )

        cli_command = _CLI_COMMANDS.get(request.command, "convert-and-validate")
        log_message(job_id, f"Using adapter: {manifest.adapter}")
        log_message(job_id, f"Model: {manifest.model_id}")
        log_message(job_id, f"Command: {cli_command}")

        # The CLI loads YAML; JSON is valid YAML, so dump the resolved manifest
        # to a temp JSON file and point the subprocess at it.
        fd, manifest_path = tempfile.mkstemp(prefix="mlx_job_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(manifest.model_dump(), f)

        env = {**os.environ, "PYTHONUNBUFFERED": "1", "MLX_LAB_ROOT": base_dir}
        # NOTE: argument-list form (no shell=True), so manifest_path cannot be
        # interpreted as shell syntax — no command-injection surface.
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "mlx_porting_lab.cli",
            cli_command,
            "--manifest",
            manifest_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=base_dir,
            env=env,
        )

        assert proc.stdout is not None
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").rstrip()
            if line:
                log_message(job_id, f"[lib] {line}")
        returncode = await proc.wait()

        if returncode == 0:
            jobs[job_id]["status"] = "succeeded"
            log_message(job_id, "✓ Conversion completed successfully")
        else:
            jobs[job_id]["status"] = "failed"
            hint = ""
            if platform.system() != "Darwin":
                hint = (
                    " Note: MLX targets Apple Silicon/Metal; the Linux CPU backend "
                    "may not be able to compile its kernels. Run real conversions "
                    "natively on Apple Silicon (./run-dev.sh)."
                )
            log_message(job_id, f"✗ Conversion failed (exit code {returncode}).{hint}")

        jobs[job_id]["output_dir"] = manifest.target.output_dir
        jobs[job_id]["report_path"] = os.path.join(
            manifest.target.output_dir, "conversion_report.json"
        )

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        log_message(job_id, f"✗ Error: {str(e)}")
        import traceback

        log_message(job_id, traceback.format_exc())
    finally:
        if manifest_path and os.path.exists(manifest_path):
            try:
                os.remove(manifest_path)
            except OSError:
                pass
        jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
        log_message(job_id, "Job finished")


@router.post("/", status_code=201)
async def create_job(request: JobCreateRequest, background_tasks: BackgroundTasks):
    global _loop
    # Capture the running loop at request time so broadcasts have a target loop
    # even before the background task starts.
    _loop = asyncio.get_running_loop()

    job_id = str(uuid4())
    jobs[job_id] = {
        "id": job_id,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest_model_id": request.manifest.get("model_id"),
        "adapter": request.manifest.get("adapter"),
    }
    job_logs[job_id] = []

    background_tasks.add_task(run_conversion_job, job_id, request)
    log_message(job_id, "Job queued")

    return {"job_id": job_id, "status": "queued"}


@router.get("/{job_id}")
async def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return {**job, "logs": job_logs.get(job_id, [])}


@router.get("/{job_id}/logs")
async def get_job_logs(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "logs": job_logs.get(job_id, [])}


@router.get("/")
async def list_jobs():
    return list(jobs.values())


@router.websocket("/ws/{job_id}")
async def job_logs_ws(websocket: WebSocket, job_id: str):
    global _loop
    await websocket.accept()
    # Ensure the broadcast loop is set for this connection's lifetime.
    _loop = asyncio.get_running_loop()
    active_connections.setdefault(job_id, []).append(websocket)

    # Send historical logs
    for line in job_logs.get(job_id, []):
        await websocket.send_text(line)

    try:
        while True:
            await websocket.receive_text()  # keep connection alive
    except WebSocketDisconnect:
        try:
            active_connections[job_id].remove(websocket)
            if not active_connections[job_id]:
                del active_connections[job_id]
        except (KeyError, ValueError):
            pass
