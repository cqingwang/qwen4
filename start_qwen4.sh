#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SPARK="$(dirname "$ROOT")"
ENV_FILE="${ENV_FILE:-$ROOT/.env.qwen4}"
exec "${PYTHON_BIN:-python3}" "$ROOT/launcher.py" --spark "$SPARK" --env-file "$ENV_FILE" "$@"
