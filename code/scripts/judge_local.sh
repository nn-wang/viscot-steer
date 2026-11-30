#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# == 0 )); then
  echo "Usage: bash scripts/judge_local.sh RESULT_DIR [RESULT_DIR ...]" >&2
  exit 2
fi
port="${JUDGE_PORT:-18919}"
url="http://127.0.0.1:$port/v1"
log="${JUDGE_SERVER_LOG:-runs/judge-server.log}"
mkdir -p "$(dirname "$log")"
"${VLLM:-vllm}" serve "${JUDGE_CHECKPOINT:-Qwen/Qwen2.5-32B-Instruct}" \
  --served-model-name viscot-judge --host 127.0.0.1 --port "$port" \
  --gpu-memory-utilization 0.95 --max-model-len 8192 --max-num-seqs 8 --enforce-eager > "$log" 2>&1 &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ready=0
for ((attempt=0; attempt<150; attempt++)); do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Judge server exited. See $log" >&2
    exit 1
  fi
  if curl -fsS --max-time 2 "$url/models" 2>/dev/null | grep -q '"viscot-judge"'; then
    ready=1
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "Judge server startup timed out. See $log" >&2
  exit 1
fi
"${PYTHON:-python}" -u -m viscot_steer.judge --api-url "$url" --model viscot-judge "$@"
