#!/usr/bin/env bash
# ACT baseline on the held-out-screw set (2026-12-01, the user): the same episodes and inputs as
# GR00T's D_overlay_offset_heldout (built by scripts/train_d_overlay_offset_heldout.sh; this script
# refuses without it), so one run compares ACT with GR00T on seen screws and on unseen ones.
#
#   setsid nohup act/train_act_heldout.sh > ~/act_runs/train_act_heldout_console.log 2>&1 &
#   STEPS=500 act/train_act_heldout.sh     (smoke: a short run into its own folder)
#
# Run with the robot idle, after GR00T's training (not alongside it), on the user's word.
# Re-running continues the latest run from its last checkpoint.
set -euo pipefail
SET=~/groot_data/D_overlay_offset_heldout
STEPS=${STEPS:-60000}
[ -f "$SET/held_out_screws.txt" ] || { echo "$SET is not built: run scripts/train_d_overlay_offset_heldout.sh first." >&2; exit 1; }
mkdir -p ~/act_runs
OUT=~/act_runs/act_overlay_offset_heldout_${STEPS}steps
if [ -f "$OUT/held_out_screws.txt" ] && ! cmp -s "$OUT/held_out_screws.txt" "$SET/held_out_screws.txt"; then
  echo "$OUT was trained with other held-out screws ($(cat "$OUT/held_out_screws.txt")): move it away first." >&2
  exit 1
fi
mkdir -p "$OUT"
cp "$SET/held_out_screws.txt" "$OUT/"
source ~/act-venv/bin/activate
python "$(dirname "$0")/train_act.py" --data "$SET" --out "$OUT" --steps "$STEPS" \
    --save-every $(( STEPS < 10000 ? STEPS : 10000 )) --resume
