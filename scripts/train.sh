#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --frozen --extra "${DEVICE:-cpu}" python -m src.cli train --model "${MODEL:-all}" "$@"
