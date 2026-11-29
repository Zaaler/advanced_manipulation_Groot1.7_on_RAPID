#!/usr/bin/env python3
"""Open-loop MAE of the "hold still" policy on one episode: the baseline a checkpoint must beat.

    python scripts/hold_still.py <dataset> <episode> [horizon=16]

Matches gr00t/eval/open_loop_eval.py: every `horizon` steps the policy sees the state and
predicts `horizon` actions; this baseline predicts the arm and gripper stay where they are
(action = state at the inference step). Prints one number, the MAE over the whole episode.
"""

import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq


def main():
    root, episode = sys.argv[1], int(sys.argv[2])
    horizon = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    with open(os.path.join(root, 'meta', 'info.json')) as f:
        info = json.load(f)
    path = os.path.join(root, info['data_path'].format(episode_chunk=episode // info['chunks_size'],
                                                       episode_index=episode))
    table = pq.read_table(path)
    state = np.array(table.column('observation.state').to_pylist())
    action = np.array(table.column('action').to_pylist())
    held = np.c_[state[:, :6], state[:, 7:8]]   # arm and gripper; the rail (6) is state only
    errors = [np.abs(action[t:t + horizon] - held[t]) for t in range(0, len(action), horizon)]
    print(np.vstack(errors).mean())


if __name__ == '__main__':
    main()
