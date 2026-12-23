#!/usr/bin/env bash
# Build the image, start it, check /health and run one sample analysis end to end.
set -euo pipefail
IMAGE=${IMAGE:-multi-agents:latest}
PORT=${PORT:-8765}
docker build -t "$IMAGE" .
CID=$(docker run -d --rm --cpus=2 -p "$PORT:8000" -e LLM_PROVIDER=offline "$IMAGE")
trap 'docker stop "$CID" >/dev/null' EXIT
for _ in $(seq 1 30); do
  curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS "http://127.0.0.1:$PORT/health"; echo
curl -fsS -X POST "http://127.0.0.1:$PORT/api/samples/sales/analyze" \
  -H 'Content-Type: application/json' -d '{}' \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print('report', r['report_id'], '|', r['narrative']['headline'], '|', len(r['visualization']['charts']), 'charts')"
echo "smoke test passed"
