#!/usr/bin/env bash
# Evaluate the checkpoints of a fine-tuning run: open-loop MAE on whole episodes, and the
# behaviour tests (scripts/behaviour_tests.py: start, descent, close at the right moments).
#
#   scripts/evaluate.sh <run folder> <training set> [<held-out set> ...]
#     held-out sets default to <training set>_holdout; give several to score every model on the
#     same ones (e.g. the centred and the randomized holdouts)
#
# Writes <run>/eval/: per checkpoint and episode a plot and log, behaviour_<step>.txt, and
# evaluation.txt, one line per checkpoint (MAE on 3 training episodes and every held-out one,
# next to the "hold still" baseline of scripts/hold_still.py, and the behaviour pass counts).
# Checkpoints already evaluated are skipped, and so are those written less than 2 minutes ago:
# finetune.sh calls this while training runs, to catch a bad run at its first checkpoint.
# ~25 s per episode per checkpoint, plus a few minutes of behaviour tests.
set -euo pipefail

RUN=$(realpath "${1:?usage: $0 <run folder> <training set> [held-out sets]}")
DATA=$(realpath "${2:?usage: $0 <run folder> <training set> [held-out sets]}")
shift 2
HOLDOUTS=("$@")
[ ${#HOLDOUTS[@]} -gt 0 ] || HOLDOUTS=("${DATA}_holdout")
NTRAIN=3
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT="$RUN/eval"

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh >/dev/null
mkdir -p "$OUT"

count() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['total_episodes'])" "$1/meta/info.json"; }
mean() { python -c "import sys; v=[float(x) for x in sys.argv[1:]]; print(f'{sum(v)/len(v):.4f}' if v else '?')" "$@"; }

# The training set's first NTRAIN episodes, then every held-out set whole.
SETS=("$DATA")
n=$(count "$DATA"); COUNTS=($(( n < NTRAIN ? n : NTRAIN )))
for h in "${HOLDOUTS[@]}"; do SETS+=("$(realpath "$h")"); COUNTS+=("$(count "$h")"); done
label() { if [ "$1" = 0 ]; then echo train; else basename "${SETS[$1]}"; fi; }

if [ ! -f "$OUT/evaluation.txt" ]; then
  {
    echo "Open-loop MAE over whole episodes, mean per set (lower is better); behaviour pass counts."
    for i in "${!SETS[@]}"; do
      base=()
      for ((e = 0; e < COUNTS[i]; e++)); do base+=("$(python "$HERE/scripts/hold_still.py" "${SETS[i]}" $e)"); done
      echo "hold still, $(label $i) (${COUNTS[i]} episodes): $(mean "${base[@]}")"
    done
  } | tee "$OUT/evaluation.txt"
fi

for CKPT in $(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -V); do
  step=${CKPT##*-}
  [ -f "$OUT/done_$step" ] && continue
  newest=$(find "$CKPT" -type f -printf '%T@\n' | sort -n | tail -1)
  { [ -n "$newest" ] && [ $(( $(date +%s) - ${newest%.*} )) -ge 120 ]; } || continue   # still being written
  line="checkpoint $step:"
  for i in "${!SETS[@]}"; do
    maes=()
    for ((e = 0; e < COUNTS[i]; e++)); do
      name="$(label $i)_ep${e}_${step}"
      python gr00t/eval/open_loop_eval.py --dataset-path "${SETS[i]}" --embodiment-tag NEW_EMBODIMENT \
        --model-path "$CKPT" --traj-ids $e --execution-horizon 16 --steps 100000 \
        --modality-keys arm gripper --save-plot-path "$OUT/$name.png" > "$OUT/$name.log" 2>&1 \
        || { echo "eval of $CKPT on $(label $i) episode $e failed ($OUT/$name.log)"; continue; }
      maes+=("$(printf %.4f "$(grep -oP 'Average MAE across all trajs: \K[0-9.e-]+' "$OUT/$name.log")")")
    done
    line+=" $(label $i) $(mean "${maes[@]}") [${maes[*]}]"
  done
  python "$HERE/scripts/behaviour_tests.py" "$CKPT" "${SETS[@]:1}" > "$OUT/behaviour_$step.txt" 2>&1 \
    || echo "behaviour tests of $CKPT failed ($OUT/behaviour_$step.txt)"
  line+=" | $(tail -1 "$OUT/behaviour_$step.txt")"
  echo "$line" | tee -a "$OUT/evaluation.txt"
  touch "$OUT/done_$step"
done
