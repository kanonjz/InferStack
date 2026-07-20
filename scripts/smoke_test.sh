#!/usr/bin/env bash
set -euo pipefail

base_url="${INFERSTACK_URL:-http://localhost:8080}"
model="${SERVED_MODEL_NAME:-default}"
auth_args=()
if [[ -n "${PUBLIC_API_KEY:-}" ]]; then
  auth_args=(-H "Authorization: Bearer ${PUBLIC_API_KEY}")
fi

curl --fail --silent --show-error "${base_url}/health/ready"
curl --fail --silent --show-error "${auth_args[@]}" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${model}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with: ready\"}],\"max_tokens\":8}" \
  "${base_url}/v1/chat/completions"

