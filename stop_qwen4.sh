#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SPARK="$(dirname "$ROOT")"
ENV_FILE="${ENV_FILE:-$ROOT/.env.qwen4}"
[ -f "$ENV_FILE" ] || { echo "qwen4: managed env missing" >&2; exit 1; }
read -r USER_NAME HEAD_MANAGEMENT_IP WORKER_MANAGEMENT_IPS < <(python3 - "$SPARK/config.yaml" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
ring = sorted(cfg["common"]["ring"]["nodes"].values(), key=lambda x: int(x["rank"]))
print(cfg["common"]["user"], *[x["lan_ip"] for x in ring])
PY
)
[ -n "${USER_NAME:-}" ] && [ -n "${HEAD_MANAGEMENT_IP:-}" ] && [ -n "${WORKER_MANAGEMENT_IPS:-}" ] || { echo "qwen4: incomplete owner inventory" >&2; exit 1; }
for ip in "$HEAD_MANAGEMENT_IP" $WORKER_MANAGEMENT_IPS; do
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$USER_NAME@$ip" "bash -s" <<'SH'
set -eu
for rank in 0 1 2 3; do
  name="qwen4-r${rank}"
  if docker ps -a --format '{{.Names}}' | grep -Fxq "$name"; then
    docker rm -f "$name" >/dev/null || exit 1
  fi
done
SH
done
echo "qwen4 stopped: exact qwen4-r0..3 containers on the four hosts only"
