#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

test_dir="$PWD/.local/test-results"
mkdir -p "$test_dir/tmp"
# Use a separate project and disposable volumes so existing demo data is untouched.
compose=(docker compose --env-file /dev/null -p "labelqa-test-$$"
  -f compose.yaml -f tests/compose.yaml --profile opensearch)

# Give the Python tools only local test settings, even if the invoking shell has
# a different database or provider configured.
test_env=(/usr/bin/env -i "PATH=$PATH" "HOME=$HOME"
  "UV_PROJECT_ENVIRONMENT=$PWD/.local/test-venv"
  "UV_CACHE_DIR=$PWD/.local/uv-cache"
  "UV_PYTHON_INSTALL_DIR=$PWD/.local/uv-python"
  "HYPOTHESIS_STORAGE_DIRECTORY=$test_dir/hypothesis"
  "COVERAGE_FILE=$test_dir/.coverage" "TMPDIR=$test_dir/tmp")

"${test_env[@]}" uv sync --locked --extra onnx
run() {
  "${test_env[@]}" uv run --no-sync "$@"
}

run python -m scripts.bootstrap
cleanup() {
  status=$?
  trap - EXIT
  if ! "${compose[@]}" down --volumes; then
    status=1
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${compose[@]}" up -d --wait --wait-timeout 150 postgres opensearch
postgres=$("${compose[@]}" port postgres 5432)
opensearch=$("${compose[@]}" port opensearch 9200)
database_url="postgresql://labels:labels@$postgres/labels"
opensearch_url="http://$opensearch"
test_env+=("LABELQA_TEST_DATABASE_URL=$database_url" "LABELQA_TEST_OPENSEARCH_URL=$opensearch_url"
  "LABELQA_DATABASE_URL=$database_url" "LABELQA_OPENSEARCH_URL=$opensearch_url")
run coverage run --branch --source=labelqa -m pytest -q
run coverage report
run python -m scripts.ingest .local/sample.json --index-opensearch
run python -m scripts.evaluate --split smoke --strategy rerank --gate --output "$test_dir/eval-smoke.json"
run python -m scripts.evaluate --keyword both --gate --output "$test_dir/eval.json"
run python -m scripts.mutation_demo
