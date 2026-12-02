#!/usr/bin/env bash
# Serve an ACT checkpoint to policy_rollout (GR00T's protocol, 127.0.0.1), like scripts/serve.sh.
#
#   act/serve_act.sh ~/act_runs/<run>/checkpoint-<step> [port=5557]
set -euo pipefail
CKPT=$(realpath "${1:?usage: $0 <checkpoint> [port]}")
PORT=${2:-5557}
source ~/act-venv/bin/activate
exec python "$(dirname "$0")/serve_act.py" "$CKPT" --port "$PORT"
