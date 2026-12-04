#!/usr/bin/env bash
# Serve the base GR00T N1.7 (no fine-tuning) through its pretrained DROID head, for
# arpa_vla's policy_rollout --zero-shot (zero_shot.py adapts RAPID's observation and action).
#
#   scripts/serve_zeroshot_droid.sh [port=5560]
#
# The base model's new_embodiment head is an untrained fine-tuning placeholder, so DROID
# (OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT: Franka + Robotiq 2F-85, exterior + wrist camera) is
# its only inference-ready single-arm head. Replies with 40-step chunks of absolute eef_9d,
# gripper and Franka joint targets (~0.2 s). Listens on 127.0.0.1 only.
set -euo pipefail

PORT=${1:-5560}
cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh
exec python gr00t/eval/run_gr00t_server.py \
  --model-path nvidia/GR00T-N1.7-3B \
  --embodiment-tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT \
  --host 127.0.0.1 \
  --port "$PORT"
