#!/usr/bin/env bash
# D_overlay_offset_heldout (2026-12-01, the user): can the depth+overlay policy pick screws it never
# saw? D_overlay_offset101's training episodes minus every episode on the held-out screws; the
# holdout (open-loop scoring) is every usable episode on those screws. Same cue, filters, steps and
# batch as D_overlay_offset101, so it differs only by the screws removed (and so ~20% fewer episodes:
# run it on seen screws too, in the same session, as the control for that).
#
#   SCREWS="Screw_1 Screw_6 ..." BUILD_ONLY=1 scripts/train_d_overlay_offset_heldout.sh
#       (build the set and its previews only: inspect them, and the ACT baseline can use the set)
#   SCREWS="Screw_1 Screw_6 ..." setsid nohup scripts/train_d_overlay_offset_heldout.sh \
#       > ~/groot_runs/train_d_overlay_offset_heldout_console.log 2>&1 &
#
# Train with the robot idle and both policy servers stopped (each holds GPU memory; the smoke run
# peaked at 73 GB of 122), on the user's word. Disk: five checkpoints of ~24 GB.
# Builds the set (skipped if built for the same screws), its stats, 5 previews; trains, saving every 2,000 steps (the Thor lost power once mid-session: a checkpoint is a usable model);
# scores the checkpoints on the held-out screws; then removes the optimizer state of the last one.
set -uo pipefail
: "${SCREWS:?set SCREWS to the held-out screws, e.g. SCREWS=\"Screw_1 Screw_6\"}"
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=~/groot_data
SET=D_overlay_offset_heldout
STEPS=10000
SAVE=2000
SRC=$(cd "$HERE/../.." && pwd)/data/screw_pick_depth

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh >/dev/null

if [ "$(cat "$G/$SET/held_out_screws.txt" 2>/dev/null)" != "$SCREWS" ] || \
   [ ! -f "$G/$SET/meta/relative_stats.json" ] || [ ! -f "$G/${SET}_holdout/meta/relative_stats.json" ]; then
  rm -rf "$G/$SET" "$G/${SET}_holdout"
  echo "$(date '+%F %T') building $SET, holding out: $SCREWS"
  # shellcheck disable=SC2086
  python "$HERE/scripts/make_training_set.py" --out "$G/$SET" --source "$SRC:centred" "$SRC:randomized" \
      --n 49 52 --seed 0 --max-image-age 1.0 --max-repeat-pct 30 --trim-still --standard-config \
      --cue overlay+offset --exclude-screws $SCREWS --train-from "$G/D_overlay_offset101/manifest.json" || exit 1
  for d in "$G/$SET" "$G/${SET}_holdout"; do
    python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path "$HERE/ur16e/ur16e_cue_config.py" || exit 1
  done
  python "$HERE/scripts/preview_training_set.py" "$G/$SET" --n 5
  echo "$SCREWS" > "$G/$SET/held_out_screws.txt"
fi
[ -n "${BUILD_ONLY:-}" ] && { echo "$(date '+%F %T') $SET built (BUILD_ONLY): previews in $G/$SET/preview"; exit 0; }

echo "$(date '+%F %T') start $SET: $STEPS steps, checkpoint every $SAVE"
"$HERE/scripts/finetune.sh" "$G/$SET" "$STEPS" 32 "$SAVE" "$G/${SET}_holdout" || echo "$(date '+%F %T') $SET failed"
run=$(ls -dt ~/groot_runs/${SET}_${STEPS}steps_* 2>/dev/null | head -1)
cp "$G/$SET/held_out_screws.txt" "$run/" 2>/dev/null
ckpt="$run/checkpoint-$STEPS"
if [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $STEPS:" "$run/eval/evaluation.txt" 2>/dev/null; then
  rm -f "$ckpt/optimizer.pt" && echo "$(date '+%F %T') $SET scored; optimizer state removed"
fi
echo "$(date '+%F %T') done"
