#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
echo "Starting mlx-porting-lab Studio"
[ -d "$ROOT/.venv" ] || uv venv "$ROOT/.venv"
VIRTUAL_ENV="$ROOT/.venv" uv pip install -e "$ROOT" -r "$ROOT/api/requirements.txt"
PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" -m uvicorn api.app.main:app --reload --port 8000 &
API_PID=$!
cd "$ROOT/frontend"; npm install; npm run dev & FRONTEND_PID=$!; cd "$ROOT"
echo "API: http://localhost:8000/docs   Frontend: http://localhost:3000"
trap "kill $API_PID $FRONTEND_PID 2>/dev/null; exit" INT TERM; wait
