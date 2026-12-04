# GR00T N1.7 on RAPID

Fine-tuning NVIDIA GR00T N1.7 to pick screws on RAPID: a UR16e on a linear rail with a Robotiq
2F-85 and a wrist D405. The data comes from arpa-agent's `arpa_vla` recorder (`collect_picks`).
GR00T runs natively on the Thor, outside the ROS container (`setup_thor.sh`).

| Path | What |
|---|---|
| `setup_thor.sh` | GR00T N1.7 install on the JetPack 7.1 Thor |
| `ur16e/ur16e_config.py` | Modality config: wrist camera; state arm, rail, gripper; action arm (relative) and gripper (absolute), 16-step chunks |
| `scripts/make_training_set.py` | Training set from the recorder's dataset: successful episodes, spread over screws, with a held-out set |
| `scripts/finetune.sh` | Fine-tune (smoke or overnight), logging step time and memory, then `evaluate.sh` |
| `scripts/serve.sh` | Serve a checkpoint over ZMQ on localhost to arpa_vla's `policy_rollout` |
| `scripts/evaluate.sh` | Every checkpoint of a run, as it is saved: open-loop MAE on whole episodes against "hold still" (`hold_still.py`), and the behaviour tests |
| `scripts/behaviour_tests.py` | Does a checkpoint start, descend and close when the expert did (the first rollout's failure, which MAE hid); `--self-check` runs the oracles |
| `ur16e/ur16e_cue_config.py` | The same with the head - fingertips offset as 3 more state values (the `offset` / `overlay+offset` sets) |
| `scripts/launch_finetune_exclude_state.py` | `finetune.sh` with `EXCLUDE_STATE=1`: the model's state input zeroed in training, evaluation and serving (vision only; runs named `*_nostate_*`); `scripts/check_state_ignored.py <ckpt> <set>` confirms a checkpoint ignores the state |
| `scripts/preview_training_set.py`, `check_raw_episodes.py`, `rollout_summary.py` | Inspect a set before training; check new raw recordings; tabulate cell rollouts |
| `act/` | The ACT baseline (LeRobot ACTPolicy, own venv), trained and served on the same sets |
| `scripts/overnight_abc.sh`, `overnight_d.sh`, `train_d_offset.sh`, `train_d_overlay_offset_heldout.sh`, `overnight_heldout.sh`, `train_n_curve.sh`, `train_vision_only.sh` | How each reported run was built and trained (A/B/C, the D sets, held-out screws, the data curve, vision only); each header says what and when |

## Steps (on the Thor)

```bash
cd ~/Isaac-GR00T && source .venv/bin/activate && source scripts/activate_thor.sh   # plain python, never `uv run`
R=~/fall-2026/arpa-agent/src/advanced_manipulation_Groot1.7_on_RAPID

# 1. Training set (reads the recorder's dataset, never writes it)
python $R/scripts/make_training_set.py --source ~/fall-2026/arpa-agent/data/screw_pick \
    --out ~/groot_data/screw_pick_n25 --n 25 --holdout 3

# Trimmed, current arm configuration only; several sources mix (held-out episodes from the first):
python $R/scripts/make_training_set.py --source <repo>/data/screw_pick_nonrandom <repo>/data/screw_pick \
    --out ~/groot_data/screw_pick_mix66 --n 33 33 --holdout 3 --trim-still --standard-config

# 2. Normalization statistics, for the set and its holdout
for d in ~/groot_data/screw_pick_n25 ~/groot_data/screw_pick_n25_holdout; do
  python gr00t/data/stats.py --dataset-path $d --embodiment-tag NEW_EMBODIMENT \
      --modality-config-path $R/ur16e/ur16e_config.py
done

# 3. Fine-tune, with the robot idle (it refuses while collect_picks runs)
$R/scripts/finetune.sh ~/groot_data/screw_pick_n25 200            # smoke, ~10 min
$R/scripts/finetune.sh ~/groot_data/screw_pick_n25 10000 32 2000  # overnight, ~5 h, ~120 GB
EXCLUDE_STATE=1 $R/scripts/finetune.sh <set> 10000 32 2500 <set>_holdout   # vision only (no joints, rail, gripper)

# Serve a checkpoint to the robot (arpa_vla policy_rollout)
$R/scripts/serve.sh ~/groot_runs/<run>/checkpoint-10000

# Re-evaluate a run (finetune.sh does this at the end)
$R/scripts/evaluate.sh ~/groot_runs/<run> ~/groot_data/screw_pick_n25
```

Results land in `~/groot_runs/<set>_<steps>steps_<time>/`: `summary.txt` (step time),
`train.log`, `tegrastats.log` (memory), and `eval/`: `evaluation.txt` (MAE per checkpoint on
3 training and all held-out episodes, next to holding still) and a plot per checkpoint and
episode. The pipeline is right when the predicted actions track the recorded ones on the
training episodes; the held-out ones show how far that carries.
