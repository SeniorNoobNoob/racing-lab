#!/usr/bin/env bash
set -euo pipefail
# Says whether the project is safe to push: format, lint, tests. Stops at the first failure.
# Usage: scripts/check.sh [--cloud]    --cloud also tests the SageMaker folder (never contacts AWS)
# Needs: uv

cd "$(dirname "${BASH_SOURCE[0]}")/.."
cloud=false
case "${1:-}" in
    "") ;;
    --cloud) cloud=true ;;
    *)
        echo "Usage: scripts/check.sh [--cloud]" >&2
        exit 2
        ;;
esac

uv run ruff format --check .
uv run ruff check .
uv run pytest -q
if "$cloud"; then
    (cd cloud && uv run pytest -q)
fi
echo "All green."
