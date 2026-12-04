"""Does a checkpoint ignore the state? Same image, two very different states, same noise seed:
with exclude_state the arm deltas (action - state) and the gripper must match.

    python scripts/check_state_ignored.py <checkpoint> <dataset>      (GR00T venv, from ~/Isaac-GR00T)

A no-state checkpoint prints IGNORES STATE (differences ~1e-7); one trained with the state, USES STATE."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from behaviour_tests import Policy, episodes  # noqa: E402

ckpt, dataset = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{ckpt}/processor_config.json"))
print('processor exclude_state:', cfg['processor_kwargs'].get('exclude_state'))
policy = Policy(ckpt)
name, states, actions, video = next(episodes(dataset))
t = len(states) // 3
image = video.get_frame_at(t).data.permute(1, 2, 0).numpy()
s1 = states[t].astype(np.float32)
s2 = s1.copy()
s2[:6] += np.array([0.3, -0.2, 0.1, 0.25, -0.3, 0.4], dtype=np.float32)
s2[6] += 0.4
s2[7] = 1.0 - s2[7]
out = []
for s in (s1, s2):
    torch.manual_seed(0)
    np.random.seed(0)
    arm, grip = policy.chunk(image, s)
    out.append((arm - s[:6], grip))
d_arm = np.abs(out[0][0] - out[1][0]).max()
d_grip = np.abs(out[0][1] - out[1][1]).max()
print(f"{name} frame {t}: max |delta arm| difference {d_arm:.2e} rad, gripper {d_grip:.2e}")
print('IGNORES STATE' if d_arm < 1e-3 and d_grip < 1e-3 else 'USES STATE')
