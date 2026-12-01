#!/usr/bin/env bash
# D_offset101 (2026-11-30, the user): the D101 episodes with the depth-derived head - fingertips
# offset in the state (11 values) and the wrist video as recorded, no overlay. Same sources,
# filters, seed and 10,000 steps as D_rgb101 / D_overlay101 / D_overlay_offset101, so it differs
# from D_rgb101 only by the offset and from D_overlay_offset101 only by the drawing. Run with the
# robot idle and no policy server loaded, on the user's word:
#
#   setsid nohup scripts/train_d_offset.sh > ~/groot_runs/train_d_offset_console.log 2>&1 &
#
# Builds the set (skipped if built), its stats, 5 preview PNGs, trains, scores the final
# checkpoint on D_offset101_holdout, then deletes its optimizer state (weights stay, no resume).
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=~/groot_data
SET=D_offset101
STEPS=10000
SRC=$(cd "$HERE/../.." && pwd)/data/screw_pick_depth

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh >/dev/null

if [ ! -f "$G/$SET/meta/relative_stats.json" ] || [ ! -f "$G/${SET}_holdout/meta/relative_stats.json" ]; then
  rm -rf "$G/$SET" "$G/${SET}_holdout"
  echo "$(date '+%F %T') building $SET"
  python "$HERE/scripts/make_training_set.py" --out "$G/$SET" --source "$SRC:centred" "$SRC:randomized" \
      --n 49 52 --holdout 5 5 --seed 0 --max-image-age 1.0 --max-repeat-pct 30 --trim-still --standard-config \
      --cue offset || exit 1
  for d in "$G/$SET" "$G/${SET}_holdout"; do
    python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path "$HERE/ur16e/ur16e_cue_config.py" || exit 1
  done
  python "$HERE/scripts/preview_training_set.py" "$G/$SET" --n 5
fi

echo "$(date '+%F %T') start $SET: $STEPS steps"
"$HERE/scripts/finetune.sh" "$G/$SET" "$STEPS" 32 "$STEPS" "$G/${SET}_holdout" || echo "$(date '+%F %T') $SET failed"
run=$(ls -dt ~/groot_runs/${SET}_${STEPS}steps_* 2>/dev/null | head -1)
ckpt="$run/checkpoint-$STEPS"
if [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $STEPS:" "$run/eval/evaluation.txt" 2>/dev/null; then
  rm -f "$ckpt/optimizer.pt" && echo "$(date '+%F %T') $SET scored; optimizer state removed"
fi
echo "$(date '+%F %T') done"
