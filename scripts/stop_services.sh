#!/usr/bin/env bash
# Stop everything started by start_services.sh. Keeps all data (chats, traces, model cache).
# Usage: scripts/stop_services.sh
set -euo pipefail

VLLM_PORT=8000
LANGFUSE_DIR="$HOME/langfuse-local"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "== Open WebUI =="
docker compose -f "$PROJECT_DIR/docker-compose.yml" stop

echo "== LangFuse =="
docker compose -f "$LANGFUSE_DIR/docker-compose.yml" --env-file "$LANGFUSE_DIR/.env" stop

echo "== model server (vLLM) =="
pkill -f "vllm serve" && echo "stopped" || echo "was not running"
