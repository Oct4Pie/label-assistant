#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

# A checkout gets its own Compose project and Docker assigns the browser port.
checkout_id=$(printf '%s' "$PWD" | cksum | cut -d ' ' -f 1)
compose=(docker compose --env-file /dev/null -p "labelqa-demo-$checkout_id"
  -f compose.yaml -f scripts/demo.compose.yaml)
case "${1:-up}" in
  up)
    if ! "${compose[@]}" up --build -d --wait --wait-timeout 120 app; then
      "${compose[@]}" down --volumes
      exit 1
    fi
    printf '\nOpen http://%s\nStop with ./scripts/demo.sh down\n' "$("${compose[@]}" port app 8000)"
    ;;
  down)
    "${compose[@]}" down --volumes
    ;;
  *)
    printf 'Usage: %s [up|down]\n' "$0" >&2
    exit 2
    ;;
esac
