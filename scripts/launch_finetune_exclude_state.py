"""GR00T's launch_finetune.py with the model's state input zeroed (config.model.exclude_state).

A vision-only policy (2026-12-03, the user): the model sees the wrist image (and the instruction),
never the joints, rail or gripper. The dataset keeps its state: GR00T still subtracts the arm state
from the arm action to train on deltas, and the executor adds them to the measured joints. The
processor saves exclude_state in processor_config.json, so the offline evaluation and the served
policy zero the state too. launch_finetune.py has no flag for it, so this wraps it; run from
~/Isaac-GR00T with launch_finetune.py's arguments (scripts/finetune.sh with EXCLUDE_STATE=1).
"""
import runpy
import sys

import gr00t.experiment.experiment as experiment

_run = experiment.run


def run(config):
    config.model.exclude_state = True
    print('exclude_state: the model sees no state (vision only)')
    return _run(config)


experiment.run = run
sys.argv[0] = 'gr00t/experiment/launch_finetune.py'
runpy.run_path('gr00t/experiment/launch_finetune.py', run_name='__main__')
