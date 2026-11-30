#!/usr/bin/env bash
# Serve a fine-tuned checkpoint to arpa_vla's policy_rollout, over ZMQ on localhost, on the Thor.
#
#   scripts/serve.sh <checkpoint> [port=5555]
#     scripts/serve.sh ~/groot_runs/screw_pick_n66_10000steps_20261127-2316/checkpoint-10000
#
# Answers GR00T's get_action with a 16-step chunk of absolute arm joint targets and gripper
# targets (4 denoising steps, the checkpoint's default; ~0.2 s per chunk). Listens on 127.0.0.1
# only: the robot container shares the host network.
set -euo pipefail

CKPT=$(realpath "${1:?usage: $0 <checkpoint> [port]}")
PORT=${2:-5555}
HERE=$(cd "$(dirname "$0")/.." && pwd)
# The config the run trained with (finetune.sh records it; older runs: the base config).
CONFIG="$HERE/ur16e/ur16e_config.py"
[ -f "$(dirname "$CKPT")/modality_config.txt" ] && CONFIG=$(cat "$(dirname "$CKPT")/modality_config.txt")
echo "modality config: $(basename "$CONFIG")" >&2

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh
exec python gr00t/eval/run_gr00t_server.py \
  --model-path "$CKPT" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$CONFIG" \
  --host 127.0.0.1 \
  --port "$PORT"
