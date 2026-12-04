#!/usr/bin/env bash
# Vision-only policies (2026-12-03, the user): the model's state input zeroed (no joints, rail or
# gripper; finetune.sh EXCLUDE_STATE=1), on the 101 sets as they are, so each compares with its twin
# that had the joints, episode for episode:
#   D_rgb101      the wrist image as recorded        (twin: D_rgb101, 3/9 on the cell)
#   D_overlay101  the image with the target drawn    (twin: D_overlay101, 4/9)
# Runs land in ~/groot_runs/<set>_nostate_10000steps_<time>. 10,000 steps, batch 32, a checkpoint
# every 2,500, as the twins; each checkpoint's optimizer state is removed once it is scored.
#
#   setsid nohup scripts/train_vision_only.sh > ~/groot_runs/train_vision_only_console.log 2>&1 &
#   SETS=D_overlay101 scripts/train_vision_only.sh      # one of them
#   STEPS=200 SAVE=200 SETS=D_rgb101 scripts/train_vision_only.sh   # smoke
#
# Train with the robot idle, on the user's word. ~5 h a run.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=~/groot_data
STEPS=${STEPS:-10000}
SAVE=${SAVE:-2500}
SETS=${SETS:-D_rgb101 D_overlay101}

for SET in $SETS; do
  echo "$(date '+%F %T') start $SET (no state): $STEPS steps, a checkpoint every $SAVE"
  EXCLUDE_STATE=1 "$HERE/scripts/finetune.sh" "$G/$SET" "$STEPS" 32 "$SAVE" "$G/${SET}_holdout" || echo "$(date '+%F %T') $SET failed"
  run=$(ls -dt ~/groot_runs/${SET}_nostate_${STEPS}steps_* 2>/dev/null | head -1)
  for ckpt in "$run"/checkpoint-*; do
    step=${ckpt##*-}
    if [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $step:" "$run/eval/evaluation.txt" 2>/dev/null; then
      rm -f "$ckpt/optimizer.pt" && echo "$(date '+%F %T') $SET checkpoint $step scored; optimizer state removed"
    fi
  done
done
echo "$(date '+%F %T') done: $SETS"
