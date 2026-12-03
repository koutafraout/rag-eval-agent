#!/usr/bin/env bash
# Start everything the project needs: model server (vLLM), LangFuse, Open WebUI.
# Usage: scripts/start_services.sh
set -euo pipefail

# --- settings (change here, not in the commands below) ---
VLLM_BIN="$HOME/.venvs/vllm/bin/vllm"
MODEL="mlx-community/Qwen3-8B-4bit"
VLLM_PORT=8000
LANGFUSE_DIR="$HOME/langfuse-local"           # LangFuse compose file + its .env (secrets, not in Git)
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$PROJECT_DIR/logs"                    # git-ignored
mkdir -p "$LOG_DIR"

echo "== 1/3 model server (vLLM) =="
if curl -s -o /dev/null -m 3 "http://127.0.0.1:$VLLM_PORT/health"; then
  echo "already running on port $VLLM_PORT"
else
  # nohup: keeps running after this terminal closes; output goes to a log file
  nohup "$VLLM_BIN" serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    --max-model-len 8192 --kv-cache-memory-bytes 2147483648 \
    > "$LOG_DIR/vllm.log" 2>&1 &
  echo "starting (log: logs/vllm.log); loading the model takes a few minutes"
  for _ in $(seq 1 120); do
    curl -s -o /dev/null -m 3 "http://127.0.0.1:$VLLM_PORT/health" && break
    sleep 5
  done
  curl -s -o /dev/null -m 3 "http://127.0.0.1:$VLLM_PORT/health" \
    || { echo "vLLM did not answer; see logs/vllm.log"; exit 1; }
  echo "ready"
fi

echo "== 2/3 LangFuse (http://localhost:3001) =="
docker compose -f "$LANGFUSE_DIR/docker-compose.yml" --env-file "$LANGFUSE_DIR/.env" \
  up -d langfuse-web langfuse-worker

echo "== 3/3 Open WebUI (http://localhost:3002) =="
docker compose -f "$PROJECT_DIR/docker-compose.yml" up -d

echo "All services started. Open: http://localhost:3002 and http://localhost:3001"
