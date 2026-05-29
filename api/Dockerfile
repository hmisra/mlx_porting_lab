# ============================================
# Stage 1: Builder (install dependencies)
# ============================================
FROM python:3.12-slim AS builder

WORKDIR /app

# Install system build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for better caching.
# The package metadata generation (pip install -e .) needs README.md and src/
# present because pyproject.toml uses the hatchling backend with a src/ layout.
COPY api/requirements.txt ./api/requirements.txt
COPY pyproject.toml ./
COPY README.md ./README.md
COPY src/ ./src/

# Install Python dependencies into a virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Use the PyTorch CPU wheel index so the Linux image stays lean (no CUDA wheels).
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r api/requirements.txt && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e .

# ============================================
# Stage 2: Development image
# ============================================
FROM python:3.12-slim AS development

WORKDIR /app

# mlx's Linux CPU backend JIT-compiles fused kernels at runtime with g++.
# Without a compiler, ops like GELU/erf fail with "g++: not found" (code 127).
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy source code (overridden by volumes in docker-compose.dev.yml)
COPY src/ ./src/
COPY api/ ./api/

# Default command for development
CMD ["uvicorn", "api.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# ============================================
# Stage 3: Production image (smaller & secure)
# ============================================
FROM python:3.12-slim AS production

WORKDIR /app

# mlx's Linux CPU backend JIT-compiles fused kernels at runtime with g++.
# Without a compiler, ops like GELU/erf fail with "g++: not found" (code 127).
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd --system --gid 1001 appgroup && \
    useradd --system --uid 1001 --gid appgroup appuser

# Copy only the virtual environment (no build tools)
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the necessary source code
COPY src/ ./src/
COPY api/ ./api/

# Conversion outputs are written under $MLX_LAB_ROOT (defaults to the workdir).
# Create them up front and hand ownership to the non-root user so jobs can write
# even when no host volume is mounted. A bind mount (see docker-compose.yml)
# can still overlay ./artifacts to persist results on the host.
ENV MLX_LAB_ROOT=/app
RUN mkdir -p /app/artifacts /app/receipts && \
    chown -R appuser:appgroup /app/artifacts /app/receipts

# Switch to non-root user
USER appuser

EXPOSE 8000

# Production command (no reload)
CMD ["uvicorn", "api.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
