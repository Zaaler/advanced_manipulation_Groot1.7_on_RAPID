#!/usr/bin/env bash
# Fine-tune GR00T N1.7 on a RAPID training set (scripts/make_training_set.py), on the Thor.
#
#   scripts/finetune.sh <training set> [steps=200] [batch=32] [save_every=steps]
#     smoke:     scripts/finetune.sh ~/groot_data/screw_pick_n25 200
#     overnight: scripts/finetune.sh ~/groot_data/screw_pick_n25 10000 32 2000   (~5 h, ~120 GB)
#
# A checkpoint is ~24 GB (model plus optimizer, so a run can resume from it); all are kept.
# Run it with the robot idle: training loads the Thor hard, and a stalling Thor stops the UR's
# program and the rail drive. It refuses while collect_picks runs.
#
# Logs step time and memory (tegrastats), then evaluates every checkpoint (scripts/evaluate.sh):
# open-loop on whole episodes, against the "hold still" baseline. The backbone stays frozen;
# the projector and the action head train.
set -euo pipefail

DATA=$(realpath "${1:?usage: $0 <training set> [steps] [batch]}")
STEPS=${2:-200}
BATCH=${3:-32}
SAVE=${4:-$STEPS}
HERE=$(cd "$(dirname "$0")/.." && pwd)
CONFIG="$HERE/ur16e/ur16e_config.py"
RUN=~/groot_runs/$(basename "$DATA")_${STEPS}steps_$(date +%Y%m%d-%H%M)

if pgrep -f collect_picks >/dev/null; then
  echo "collect_picks is running: train with the robot idle (see the header)." >&2
  exit 1
fi
for d in "$DATA" "${DATA}_holdout"; do
  [ -f "$d/meta/relative_stats.json" ] || { echo "$d has no stats: run gr00t/data/stats.py on it first." >&2; exit 1; }
done

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh
mkdir -p "$RUN"
echo "run folder: $RUN"

tegrastats --interval 5000 --logfile "$RUN/tegrastats.log" &
TEGRA=$!
trap 'kill $TEGRA 2>/dev/null || true' EXIT

start=$(date +%s)
python gr00t/experiment/launch_finetune.py \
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
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  2>&1 | tee "$RUN/train.log"
end=$(date +%s)
echo "training: $STEPS steps in $((end - start)) s ($(python -c "print(f'{($end - $start) / $STEPS:.2f}')") s/step incl. loading)" | tee "$RUN/summary.txt"

"$HERE/scripts/evaluate.sh" "$RUN" "$DATA"
echo "done: $RUN (summary.txt, train.log, tegrastats.log, eval/)"
