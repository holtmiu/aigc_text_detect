#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${AIGC_TMUX_SESSION:-aigc-detect}"
cd "$ROOT"
tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "bash scripts/start.sh 2>&1 | tee -a logs/uvicorn.log; echo EXIT:\$?; exec bash"
echo "started tmux session: $SESSION"
