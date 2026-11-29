#!/usr/bin/env python3
"""One line per policy rollout (arpa_vla policy_rollout's data/rollouts/<time>_<part>/ folders).

    python3 scripts/rollout_summary.py <repo>/data/rollouts/2026112[9]-*_Screw_31

Per rollout: its settings, segments run, whether it closed, how far below hover and how far
sideways (by UR16e DH forward kinematics of the executed joints, from the hover joints) the
close happened, the gripper's object flag at the close, and whether it lifted. The expert's
Screw_31 closes, for comparison: 137.0-137.7 mm below hover, about (-6.6, +5.7) mm sideways in
the arm's base frame. Whether the screw stayed held through the lift is the user's call (the
log has no check for it); record it with the rollout.
"""

import glob
import json
import os
import sys

import numpy as np

DH_D = [0.1807, 0, 0, 0.17415, 0.11985, 0.11655]
DH_A = [0, -0.4784, -0.36, 0, 0, 0]
DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def flange(q):
    t = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i])
        t = t @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st],
                          [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return t[:3, 3]


def summary(folder):
    log = [json.loads(line) for line in open(os.path.join(folder, 'log.jsonl')) if line.strip()]
    start = next((e for e in log if e['event'] == 'start'), None)
    if start is None:
        return f"{os.path.basename(folder)}: no start event"
    args = start.get('args', {})
    mode = 'preview' if args.get('preview_only') else 'shadow' if args.get('shadow') else 'run'
    hover = flange(start['hover'])
    segments = [e for e in log if e['event'] == 'segment']
    executed = [e for e in segments if e.get('decision') == 'execute']
    close = next((e for e in log if e['event'] == 'close'), None)
    text = f"{os.path.basename(folder)}: {mode} k={args.get('k')} slow={args.get('slow')}, " \
           f"{len(executed)}/{len(segments)} segments executed"
    if close is not None:
        # The arm at the close: the last executed step of the segment that committed to it.
        seg = max(e['segment'] for e in executed if e['t'] <= close['t'])
        z = np.load(os.path.join(folder, f'segment_{seg:03d}.npz'))
        n = int(z['steps'])   # 0: the close came before any step, where the arm stood
        d = (flange(z['arm'][n - 1] if n else z['state'][:6]) - hover) * 1000
        text += f", close {abs(d[2]):.1f} mm below hover, sideways ({d[0]:+.1f}, {d[1]:+.1f}) mm, " \
                f"object {'yes' if close.get('object') else 'no'}"
    else:
        text += ', no close'
    text += ', lifted' if any(e['event'] == 'lifted' for e in log) else ''
    stop = next((e for e in log if e['event'] == 'stopped'), None)
    return text + (f", stopped: {stop.get('why')}" if stop else '')


if __name__ == '__main__':
    folders = sorted(f for a in sys.argv[1:] for f in glob.glob(a) if os.path.isdir(f))
    if not folders:
        sys.exit(__doc__)
    for f in folders:
        print(summary(f))
