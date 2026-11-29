#!/usr/bin/env bash
# The A/B/C comparison (2026-11-28), one run after another, unattended. Run with the robot idle:
#
#   setsid nohup scripts/overnight_abc.sh > ~/groot_runs/overnight_abc_console.log 2>&1 &
#
#   A    66 centred (data/screw_pick_nonrandom)         5,000 steps, checkpoint every 1,000
#   B    66 randomized (data/screw_pick)                5,000 steps, checkpoint every 1,000
#   C66  33 + 33                                        5,000 steps, checkpoint every 1,000
#   C132 66 + 66                                       10,000 steps, checkpoint every 1,250
#
# Every set is trimmed and standard-configuration only, seed 0. Each source's held-out episodes
# (3 centred, 5 randomized) are the same in every set, and every model is scored on both
# (abc_A_centred66_holdout, abc_B_random66_holdout). Sets already built are kept.
#
# Every checkpoint is kept whole (~24 GiB with the optimizer). Disk guard: below MIN_FREE_GB
# free, the optimizer state of the oldest checkpoint that evaluate.sh has already scored is
# deleted (~13 GiB; the weights stay, so it can still be served and evaluated, not resumed).
set -uo pipefail

MIN_FREE_GB=${MIN_FREE_GB:-40}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA=$(cd "$HERE/../.." && pwd)/data
G=~/groot_data
F=(--seed 0 --max-image-age 1.0 --max-repeat-pct 30 --trim-still --standard-config)
HOLD=("$G/abc_A_centred66_holdout" "$G/abc_B_random66_holdout")

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh >/dev/null

build() {   # <out> <make_training_set args...>
  local out=$1; shift
  if [ -f "$out/meta/relative_stats.json" ] && [ -f "$out/meta/info.json" ]; then echo "kept $out"; return 0; fi
  rm -rf "$out" "${out}_holdout"
  python "$HERE/scripts/make_training_set.py" --out "$out" "$@" "${F[@]}" || return 1
  for d in "$out" "${out}_holdout"; do
    [ -d "$d" ] || continue
    python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path "$HERE/ur16e/ur16e_config.py" || return 1
  done
}

free_gb() { df -BG --output=avail ~ | tail -1 | tr -dc 0-9; }

guard() {   # strips the optimizer state of scored checkpoints while free space is low
  while sleep 60; do
    [ "$(free_gb)" -ge "$MIN_FREE_GB" ] && continue
    for ckpt in $(ls -d ~/groot_runs/abc_*/checkpoint-* 2>/dev/null | sort -V); do
      step=${ckpt##*-}
      [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $step:" "$(dirname "$ckpt")/eval/evaluation.txt" 2>/dev/null || continue
      echo "$(date '+%F %T') guard: $(free_gb) GiB free, removing $ckpt/optimizer.pt"
      rm -f "$ckpt/optimizer.pt"
      break
    done
  done
}

echo "$(date '+%F %T') building sets"
build "$G/abc_A_centred66" --source "$DATA/screw_pick_nonrandom" --n 66 --holdout 3 &&
build "$G/abc_B_random66" --source "$DATA/screw_pick" --n 66 --holdout 5 &&
build "$G/abc_C66_mixed" --source "$DATA/screw_pick_nonrandom" "$DATA/screw_pick" --n 33 33 --holdout 3 5 &&
build "$G/abc_C132_mixed" --source "$DATA/screw_pick_nonrandom" "$DATA/screw_pick" --n 66 66 --holdout 3 5 ||
  { echo "set build failed"; exit 1; }

guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null || true' EXIT

for job in "abc_A_centred66 5000 1000" "abc_B_random66 5000 1000" "abc_C66_mixed 5000 1000" \
           "abc_C132_mixed 10000 1250"; do
  read -r set steps save <<< "$job"
  echo "$(date '+%F %T') start $set: $steps steps, every $save; $(free_gb) GiB free"
  "$HERE/scripts/finetune.sh" "$G/$set" "$steps" 32 "$save" "${HOLD[@]}" || echo "$(date '+%F %T') $set failed"
done
echo "$(date '+%F %T') all done; $(free_gb) GiB free"
