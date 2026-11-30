#!/usr/bin/env bash
# The D comparison (2026-11-30), on the depth collection (data/screw_pick_depth, the servo_descend
# expert), one run after another, unattended. Run with the robot idle, on the user's word:
#
#   setsid nohup scripts/overnight_d.sh > ~/groot_runs/overnight_d_console.log 2>&1 &
#
#   D_rgb_centred49       49 centred, plain wrist      4,600 steps (~23 epochs, as A's 5,000 on 6,988 frames)
#   D_rgb101              49 centred + 52 randomized  10,000 steps (~25 epochs)
#   D_overlay101          the same 101, circle and X  10,000 steps
#   D_overlay_offset101   + head - tips state (11)    10,000 steps
#
# Sets: make_training_set.py (see the ledger, 2026-11-29); identical episodes across the three
# D101 sets, D_rgb_centred49 is their centred half. Held out: the RGB models are scored on
# D_rgb101_holdout (5 centred + 5 randomized), the cue models on their own holdout of the same
# 10 episodes. Only the final checkpoint is saved (the user: A's final was its best); once
# evaluate.sh has scored it, its optimizer state (~13 GiB) is deleted: weights stay, no resume.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=~/groot_data
free_gb() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }

for set in D_rgb_centred49 D_rgb101 D_overlay101 D_overlay_offset101; do
  for d in "$G/$set" "$G/${set}_holdout"; do
    [ -f "$d/meta/relative_stats.json" ] || { echo "$d is not built (or has no stats)"; exit 1; }
  done
done

for job in "D_rgb_centred49 4600 D_rgb101_holdout" "D_rgb101 10000 D_rgb101_holdout" \
           "D_overlay101 10000 D_overlay101_holdout" "D_overlay_offset101 10000 D_overlay_offset101_holdout"; do
  read -r set steps holdout <<< "$job"
  echo "$(date '+%F %T') start $set: $steps steps; $(free_gb) GiB free"
  "$HERE/scripts/finetune.sh" "$G/$set" "$steps" 32 "$steps" "$G/$holdout" || echo "$(date '+%F %T') $set failed"
  run=$(ls -dt ~/groot_runs/${set}_${steps}steps_* 2>/dev/null | head -1)
  ckpt="$run/checkpoint-$steps"
  if [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $steps:" "$run/eval/evaluation.txt" 2>/dev/null; then
    rm -f "$ckpt/optimizer.pt" && echo "$(date '+%F %T') $set scored; optimizer state removed"
  fi
done
echo "$(date '+%F %T') all done; $(free_gb) GiB free"
