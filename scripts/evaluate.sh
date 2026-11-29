#!/usr/bin/env bash
# Open-loop evaluation of every checkpoint of a fine-tuning run, on whole episodes.
#
#   scripts/evaluate.sh <run folder> <training set> [train episodes=3]
#
# Each checkpoint predicts 16-step chunks along recorded episodes: every held-out episode
# (<training set>_holdout) and the first few training ones. Writes <run>/eval/: a plot and log
# per checkpoint and episode, and evaluation.txt, the MAE per checkpoint (mean over episodes)
# next to the "hold still" baseline (scripts/hold_still.py). A checkpoint that beats the
# baseline on the held-out episodes predicts motion better than standing still. ~25 s per
# episode per checkpoint. Run it with the robot idle, like training.
set -euo pipefail

RUN=$(realpath "${1:?usage: $0 <run folder> <training set> [train episodes]}")
DATA=$(realpath "${2:?usage: $0 <run folder> <training set> [train episodes]}")
NTRAIN=${3:-3}
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT="$RUN/eval"

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh
mkdir -p "$OUT"

episodes() {  # episode count of a dataset
  python -c "import json,sys; print(json.load(open(sys.argv[1]))['total_episodes'])" "$1/meta/info.json"
}
declare -A SETS=([train]="$DATA" [holdout]="${DATA}_holdout")
declare -A COUNT=([train]=$(( $(episodes "$DATA") < NTRAIN ? $(episodes "$DATA") : NTRAIN ))
                  [holdout]=$(episodes "${DATA}_holdout"))

mean() { python -c "import sys; v=[float(x) for x in sys.argv[1:]]; print(f'{sum(v)/len(v):.4f}' if v else '?')" "$@"; }

{
  echo "Open-loop MAE over whole episodes, mean over episodes (lower is better)."
  for which in train holdout; do
    base=()
    for ((e = 0; e < COUNT[$which]; e++)); do base+=("$(python "$HERE/scripts/hold_still.py" "${SETS[$which]}" $e)"); done
    echo "hold still, $which (${COUNT[$which]} episodes): $(mean "${base[@]}")"
  done
} | tee "$OUT/evaluation.txt"

for CKPT in $(ls -d "$RUN"/checkpoint-* | sort -V); do
  step=${CKPT##*-}
  line="checkpoint $step:"
  for which in train holdout; do
    maes=()
    for ((e = 0; e < COUNT[$which]; e++)); do
      name="${which}_ep${e}_${step}"
      python gr00t/eval/open_loop_eval.py \
        --dataset-path "${SETS[$which]}" \
        --embodiment-tag NEW_EMBODIMENT \
        --model-path "$CKPT" \
        --traj-ids $e \
        --execution-horizon 16 \
        --steps 100000 \
        --modality-keys arm gripper \
        --save-plot-path "$OUT/$name.png" \
        > "$OUT/$name.log" 2>&1 || { echo "eval of $CKPT on $which episode $e failed ($OUT/$name.log)"; continue; }
      maes+=("$(printf %.4f "$(grep -oP 'Average MAE across all trajs: \K[0-9.e-]+' "$OUT/$name.log")")")
    done
    line+=" $which $(mean "${maes[@]}") [${maes[*]}]"
  done
  echo "$line" | tee -a "$OUT/evaluation.txt"
done
echo "done: $OUT/evaluation.txt"
