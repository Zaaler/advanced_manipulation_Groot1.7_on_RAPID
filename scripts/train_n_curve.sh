#!/usr/bin/env bash
# How much data does the depth-cue policy need, on seen and unseen screws? (2026-12-02, the user.)
# Every set holds out the same 8 screws as D_overlay_offset_heldout (Screw_0 2 10 13 20 25 27 34):
# its training episodes are D_offset101's minus every episode on them (74: 36 centred, 38
# randomized on 26 screws); the holdout is every episode on the 8 screws, the same in all sets.
# N is the first N of one seeded order (make_training_set.py covering_order): round-robin over the
# screws, centred and randomized alternating, so N = 25 covers 25 screws (11 + 14), N = 50 all 26
# (23 + 27), and the sets nest (25 in 50 in 74): the curve varies the examples, not the coverage. Depth-only at 25, 50, 74, and
# depth+overlay at 25 (its 74 is D_overlay_offset_heldout). Same recipe as D_offset101 otherwise:
# 10,000 steps, batch 32. The cell test of each: the 8 unseen and the 26 seen screws, same session.
#
#   BUILD_ONLY=1 scripts/train_n_curve.sh      # build the sets, stats, previews; check the nesting
#   setsid nohup scripts/train_n_curve.sh > ~/groot_runs/train_n_curve_console.log 2>&1 &
#   SETS="D_offset_ho50" scripts/train_n_curve.sh   # a subset, in this order
#
# Train with the robot idle and the policy servers stopped, on the user's word. ~4.7 h a run.
# Disk: a checkpoint every 2,500 steps (4 of ~24 GB a run); after each run the optimizer state of
# every scored checkpoint is removed (~12 GB each left), so the four runs stay under ~250 GB.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
G=~/groot_data
STEPS=10000
SAVE=2500
SRC=$(cd "$HERE/../.." && pwd)/data/screw_pick_depth
SCREWS="Screw_0 Screw_2 Screw_10 Screw_13 Screw_20 Screw_25 Screw_27 Screw_34"
SETS=${SETS:-D_offset_ho25 D_overlay_offset_ho25 D_offset_ho50 D_offset_ho74}

counts() {   # their sum is N (make_training_set.py takes the first N of covering_order)
  case $1 in
    *ho25) echo "12 13" ;; *ho50) echo "24 26" ;; *ho74) echo "36 38" ;;
    *) echo "unknown N in $1" >&2; return 1 ;;
  esac
}
cue() { case $1 in D_overlay_offset_*) echo overlay+offset ;; D_offset_*) echo offset ;; esac; }

cd ~/Isaac-GR00T
source .venv/bin/activate
source scripts/activate_thor.sh >/dev/null

for SET in $SETS; do
  if [ ! -f "$G/$SET/meta/relative_stats.json" ] || [ ! -f "$G/${SET}_holdout/meta/relative_stats.json" ]; then
    rm -rf "$G/$SET" "$G/${SET}_holdout"
    echo "$(date '+%F %T') building $SET (--n $(counts $SET), --cue $(cue $SET), screws held out: $SCREWS)"
    # shellcheck disable=SC2046,SC2086
    python "$HERE/scripts/make_training_set.py" --out "$G/$SET" --source "$SRC:centred" "$SRC:randomized" \
        --n $(counts $SET) --seed 0 --max-image-age 1.0 --max-repeat-pct 30 --trim-still --standard-config \
        --cue "$(cue $SET)" --exclude-screws $SCREWS --train-from "$G/D_offset101/manifest.json" || exit 1
    for d in "$G/$SET" "$G/${SET}_holdout"; do
      python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT \
          --modality-config-path "$HERE/ur16e/ur16e_cue_config.py" || exit 1
    done
    python "$HERE/scripts/preview_training_set.py" "$G/$SET" --n 5
  fi
  echo "$SCREWS" > "$G/$SET/held_out_screws.txt"
done

# Nesting, the shared holdout, and the 74 against D_overlay_offset_heldout, from the manifests.
python - "$G" $SETS <<'EOF' || exit 1
import json, sys
g, names = sys.argv[1], sys.argv[2:]
ids = lambda s: {e['episode_id'] for e in json.load(open(f"{g}/{s}/manifest.json"))['episodes']}
sets = {s: ids(s) for s in names}
held = {s: ids(s + '_holdout') for s in names}
depth = sorted((s for s in names if s.startswith('D_offset_')), key=lambda s: len(sets[s]))
ok = all(sets[a] <= sets[b] for a, b in zip(depth, depth[1:]))
for a, b in zip(depth, depth[1:]):
    print(f"{a} ({len(sets[a])}) in {b} ({len(sets[b])}): {sets[a] <= sets[b]}")
for s in names:
    if s.startswith('D_overlay_offset_'):
        twin = s.replace('D_overlay_offset_', 'D_offset_')
        if twin in sets:
            print(f"{s} = {twin}: {sets[s] == sets[twin]}"); ok &= sets[s] == sets[twin]
if 'D_offset_ho74' in sets:
    same = sets['D_offset_ho74'] == ids('D_overlay_offset_heldout')
    print(f"D_offset_ho74 = D_overlay_offset_heldout's episodes: {same}"); ok &= same
one = len({frozenset(h) for h in held.values()}) == 1
print('same holdout in all:', one, f"({len(next(iter(held.values())))} episodes)")
ok &= one and not any(sets[s] & held[s] for s in names)
sys.exit(0 if ok else 1)
EOF
[ "${BUILD_ONLY:-0}" = 1 ] && { echo "$(date '+%F %T') built: $SETS (BUILD_ONLY)"; exit 0; }

for SET in $SETS; do
  echo "$(date '+%F %T') start $SET: $STEPS steps, a checkpoint every $SAVE"
  "$HERE/scripts/finetune.sh" "$G/$SET" "$STEPS" 32 "$SAVE" "$G/${SET}_holdout" || echo "$(date '+%F %T') $SET failed"
  run=$(ls -dt ~/groot_runs/${SET}_${STEPS}steps_* 2>/dev/null | head -1)
  cp "$G/$SET/held_out_screws.txt" "$run/" 2>/dev/null
  for ckpt in "$run"/checkpoint-*; do
    step=${ckpt##*-}
    if [ -f "$ckpt/optimizer.pt" ] && grep -q "^checkpoint $step:" "$run/eval/evaluation.txt" 2>/dev/null; then
      rm -f "$ckpt/optimizer.pt" && echo "$(date '+%F %T') $SET checkpoint $step scored; optimizer state removed"
    fi
  done
done
echo "$(date '+%F %T') done: $SETS"
