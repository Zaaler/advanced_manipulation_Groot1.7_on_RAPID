#!/usr/bin/env bash
# Fine-tune GR00T N1.7 on a RAPID training set (scripts/make_training_set.py), on the Thor.
#
#   scripts/finetune.sh <training set> [steps=200] [batch=32] [save_every=steps] [held-out sets...]
#     smoke:     scripts/finetune.sh ~/groot_data/screw_pick_n25 200
#     overnight: scripts/finetune.sh ~/groot_data/screw_pick_n25 10000 32 2000   (~5 h, ~120 GB)
#   Held-out sets default to <training set>_holdout.
#
# A checkpoint is ~24 GB (model plus optimizer, so a run can resume from it); all are kept.
# Run it with the robot idle: training loads the Thor hard, and a stalling Thor stops the UR's
# program and the rail drive. It refuses while collect_picks runs.
#
# Logs step time and memory (tegrastats). Every checkpoint is evaluated (scripts/evaluate.sh:
# open-loop MAE against "hold still", and the behaviour tests) within minutes of being saved,
# while training goes on, so a bad run shows at its first checkpoint: watch
# <run>/eval/evaluation.txt. The backbone stays frozen; the projector and the action head train.
#
# EXCLUDE_STATE=1: a vision-only policy, the model's state input zeroed in training, evaluation and
# serving (scripts/launch_finetune_exclude_state.py); the run folder gets a _nostate suffix.
set -euo pipefail

DATA=$(realpath "${1:?usage: $0 <training set> [steps] [batch]}")
STEPS=${2:-200}
BATCH=${3:-32}
SAVE=${4:-$STEPS}
shift $(( $# < 4 ? $# : 4 ))
HOLDOUTS=("$@")
[ ${#HOLDOUTS[@]} -gt 0 ] || HOLDOUTS=("${DATA}_holdout")
HERE=$(cd "$(dirname "$0")/.." && pwd)
CONFIG="$HERE/ur16e/ur16e_config.py"
# The cue sets (make_training_set.py --cue overlay+offset) carry the "target" state key.
grep -q '"target"' "$DATA/meta/modality.json" && CONFIG="$HERE/ur16e/ur16e_cue_config.py"
EXCLUDE_STATE=${EXCLUDE_STATE:-0}
LAUNCH=gr00t/experiment/launch_finetune.py
[ "$EXCLUDE_STATE" = 1 ] && LAUNCH="$HERE/scripts/launch_finetune_exclude_state.py"
RUN=~/groot_runs/$(basename "$DATA")$([ "$EXCLUDE_STATE" = 1 ] && echo _nostate)_${STEPS}steps_$(date +%Y%m%d-%H%M)
# Colour jitter: narrowed for the one-scene collection with depth (brain decision 2026-11-29; it would
# also tint the cue sets' circle and X); the A/B/C sets of 2026-11-28 trained with the wide one.
JITTER=${JITTER:-"brightness 0.1 contrast 0.1 saturation 0.1 hue 0.02"}

if pgrep -f collect_picks >/dev/null; then
  echo "collect_picks is running: train with the robot idle (see the header)." >&2
  exit 1
fi
for d in "$DATA" "${HOLDOUTS[@]}"; do
  [ -f "$d/meta/relative_stats.json" ] || { echo "$d has no stats: run gr00t/data/stats.py on it first." >&2; exit 1; }
done

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh
mkdir -p "$RUN"
echo "$CONFIG" > "$RUN/modality_config.txt"   # serve.sh serves the run's checkpoints with it
echo "run folder: $RUN (modality config $(basename "$CONFIG"))"

tegrastats --interval 5000 --logfile "$RUN/tegrastats.log" &
TEGRA=$!
# Evaluate checkpoints as they are saved (evaluate.sh skips the ones done or still being written).
( while kill -0 $$ 2>/dev/null; do sleep 120; "$HERE/scripts/evaluate.sh" "$RUN" "$DATA" "${HOLDOUTS[@]}" \
    >> "$RUN/eval_watch.log" 2>&1 || true; done ) &
WATCH=$!
trap 'kill $TEGRA $WATCH 2>/dev/null || true' EXIT

start=$(date +%s)
python "$LAUNCH" \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path "$DATA" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$CONFIG" \
  --num-gpus 1 \
  --output-dir "$RUN" \
  --max-steps "$STEPS" \
  --save-steps "$SAVE" \
  --save-total-limit $(( STEPS / SAVE + 1 )) \
  --global-batch-size "$BATCH" \
  --no-tune-llm --no-tune-visual --tune-projector --tune-diffusion-model \
  --no-use-wandb \
  --dataloader-num-workers 4 \
  --color-jitter-params $JITTER \
  2>&1 | tee "$RUN/train.log"
end=$(date +%s)
echo "training: $STEPS steps in $((end - start)) s ($(python -c "print(f'{($end - $start) / $STEPS:.2f}')") s/step incl. loading)" | tee "$RUN/summary.txt"

kill $WATCH 2>/dev/null || true
while pgrep -f "[b]ehaviour_tests.py $RUN|[o]pen_loop_eval.py.*$RUN" >/dev/null; do sleep 10; done   # a watcher pass
sleep 125   # the last checkpoint must be 2 min old for evaluate.sh
"$HERE/scripts/evaluate.sh" "$RUN" "$DATA" "${HOLDOUTS[@]}"
echo "done: $RUN (summary.txt, train.log, tegrastats.log, eval/)"
