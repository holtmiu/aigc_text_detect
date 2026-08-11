#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a
source .env
set +a
PORT="${AIGC_PORT:-39080}"
HOST="${AIGC_HOST:-0.0.0.0}"
echo "[start] BACKEND=$TEXT_DETECT_BACKEND DEVICE=$TEXT_DETECT_DEVICE PORT=$PORT ROOT=$ROOT"
mkdir -p logs
exec python -m uvicorn app.main:app --host "$HOST" --port "$PORT"
