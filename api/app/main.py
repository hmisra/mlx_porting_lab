"""
mlx-porting-lab Studio API

FastAPI backend that wraps the existing mlx_porting_lab library
and provides job management + real-time updates.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import adapters, generation, jobs, manifests


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🚀 mlx-porting-lab Studio API starting up...")
    # In future: initialize job queue, DB connection, etc.
    yield
    # Shutdown
    print("👋 Shutting down...")


app = FastAPI(
    title="mlx-porting-lab Studio API",
    description="Backend for the modern web UI for porting models to Apple MLX",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS for local development with Next.js
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(adapters.router, prefix="/api/adapters", tags=["Adapters"])
app.include_router(manifests.router, prefix="/api/manifests", tags=["Manifests"])
app.include_router(jobs.router, prefix="/api/jobs", tags=["Jobs"])
app.include_router(generation.router, prefix="/api/generation", tags=["Generation (HiDream)"])


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "mlx-porting-lab-studio-api"}


@app.get("/")
async def root():
    return {"message": "mlx-porting-lab Studio API", "docs": "/docs", "health": "/api/health"}
