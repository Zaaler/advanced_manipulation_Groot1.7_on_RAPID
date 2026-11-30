#!/usr/bin/env python3
"""Behaviour tests of a checkpoint on held-out episodes: does it start, descend and close when
the expert did? Run in GR00T's venv, on the Thor.

    python scripts/behaviour_tests.py <checkpoint> <held-out set> [<held-out set> ...] [--samples 3]
    python scripts/behaviour_tests.py --self-check <held-out set>   # the tests themselves: replaying
        # the recorded actions must pass everything, holding still must fail start/descent/close

Open-loop MAE hides the failure of the first rollout (2026-11-28): a model that predicts a move
only once it has begun is "one chunk late" and scores well, yet on the robot it never starts the
descent. These tests ask the decisive questions frame by frame, each chunk sampled --samples
times (the diffusion head is stochastic) and passing by majority:

  start    at the first frame, the chunk moves (some joint changes > 0.002 rad).
  descent  at the frame before the expert's descent, the chunk's flange drop over 16 steps is at
           least half the expert's.
  early    before that (more than 8 frames ahead), no chunk drops more than half the expert's
           drop (a descent started too soon).
  close    8 frames before the expert's close, the chunk commits to closing (the gripper target
           >= 0.9 from some step to the chunk's end: arpa_vla rollout_guard.plan_segment's rule).
  no-early-close  more than 16 frames before the close, no chunk commits to closing.

The descent is found by the flange (UR16e DH forward kinematics) going down > 3 mm in a step.
Prints one line per episode and a summary line (pass counts), the last line of the output.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

DH_D = [0.1807, 0, 0, 0.17415, 0.11985, 0.11655]
DH_A = [0, -0.4784, -0.36, 0, 0, 0]
DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
TASK = 'pick up the screw'
CLOSE_ABOVE = 0.9


def flange_z(q):
    """World z of the flange up to a constant: the arm hangs, so world z = -(base-frame z)."""
    t = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i])
        t = t @ np.array([[ct, -st * ca, st * sa, DH_A[i] * ct], [st, ct * ca, -ct * sa, DH_A[i] * st],
                          [0, sa, ca, DH_D[i]], [0, 0, 0, 1]])
    return -t[2, 3]


def commits_close(gripper):
    """The first step from which the target stays closed to the chunk's end, or None."""
    closed = np.asarray(gripper) >= CLOSE_ABOVE
    for c in range(len(closed)):
        if closed[c:].all():
            return c
    return None


class Policy:
    def __init__(self, checkpoint):
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self._policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=checkpoint,
                                   device='cuda' if torch.cuda.is_available() else 'cpu')

    def chunk(self, image, state):
        state = np.asarray(state, dtype=np.float32)
        parts = {'arm': state[None, None, :6], 'rail': state[None, None, 6:7], 'gripper': state[None, None, 7:8]}
        if len(state) == 11:   # the cue sets (ur16e_cue_config.py): + target
            parts['target'] = state[None, None, 8:11]
        obs = {'video': {'wrist': image[None, None]},
               'state': parts,
               'language': {'annotation.human.task_description': [[TASK]]}}
        action, _ = self._policy.get_action(obs)
        return np.asarray(action['arm'])[0].astype(float), np.asarray(action['gripper'])[0, :, 0].astype(float)


def episodes(dataset):
    from torchcodec.decoders import VideoDecoder
    for path in sorted(glob.glob(os.path.join(dataset, 'data', 'chunk-*', 'episode_*.parquet'))):
        index = os.path.basename(path)[len('episode_'):-len('.parquet')]
        chunk = os.path.basename(os.path.dirname(path))
        video = os.path.join(dataset, 'videos', chunk, 'observation.images.wrist', f'episode_{index}.mp4')
        table = pq.read_table(path)
        yield (f"{os.path.basename(dataset)}#{int(index)}", np.array(table.column('observation.state').to_pylist()),
               np.array(table.column('action').to_pylist()), VideoDecoder(video))


def majority(votes):
    return sum(votes) * 2 > len(votes)


def replay(states, actions, still=False):
    """Oracle chunks for --self-check: the recorded next 16 actions, or the state held."""
    def chunk(t):
        if still:
            return np.tile(states[t, :6], (16, 1)), np.full(16, actions[max(t - 1, 0), 6])
        rows = actions[np.minimum(np.arange(t, t + 16), len(actions) - 1)]
        return rows[:, :6], rows[:, 6]
    return chunk


def test_episode(chunk_at, states, actions, samples):
    """chunk_at(t) -> (arm (16, 6), gripper (16,)) for frame t."""
    z = np.array([flange_z(q) for q in states[:, :6]])
    steps_down = np.flatnonzero(np.diff(z) < -0.003)
    descent = int(steps_down[0]) if len(steps_down) else None
    close = int(np.argmax(actions[:, 6] >= CLOSE_ABOVE)) if (actions[:, 6] >= CLOSE_ABOVE).any() else None

    def sample(t):
        return [chunk_at(t) for _ in range(samples)]

    out = {}
    out['start'] = majority([np.abs(arm - states[0, :6]).max() > 0.002 for arm, _ in sample(0)])
    if descent is not None and descent >= 1:
        t = descent - 1
        expert = z[t] - z[min(t + 16, len(z) - 1)]
        out['descent'] = majority([z[t] - flange_z(arm[15]) >= 0.5 * expert for arm, _ in sample(t)])
        early = [s for s in range(0, t - 8, 8)]
        out['early'] = not any(majority([z[s] - flange_z(arm[15]) >= 0.5 * expert for arm, _ in sample(s)])
                               for s in early)
    if close is not None and close >= 8:
        out['close'] = majority([commits_close(g) is not None for _, g in sample(close - 8)])
        before = [s for s in range(0, close - 16, 8)]
        out['no-early-close'] = not any(majority([commits_close(g) is not None for _, g in sample(s)])
                                        for s in before)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', nargs='?')
    p.add_argument('datasets', nargs='+', help='held-out sets (LeRobot v2.1)')
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--self-check', action='store_true', help='run the recorded-replay and hold-still oracles')
    args = p.parse_args()
    if args.self_check:
        datasets = ([args.checkpoint] if args.checkpoint else []) + args.datasets
        for label, still in (('replay (must pass)', False), ('hold still (must fail)', True)):
            totals = {}
            for dataset in datasets:
                for _, states, actions, _ in episodes(dataset):
                    for k, v in test_episode(replay(states, actions, still), states, actions, 1).items():
                        passed, count = totals.get(k, (0, 0))
                        totals[k] = (passed + int(v), count + 1)
            print(f"{label}: " + ', '.join(f"{k} {p}/{n}" for k, (p, n) in totals.items()))
        return 0
    policy = Policy(args.checkpoint)
    totals = {}
    for dataset in args.datasets:
        for name, states, actions, video in episodes(dataset):
            frame = lambda t, v=video: v[int(t)].permute(1, 2, 0).numpy()   # noqa: E731
            chunk_at = lambda t, s=states, f=frame: policy.chunk(f(t), s[t])  # noqa: E731
            result = test_episode(chunk_at, states, actions, args.samples)
            print(f"{name}: " + ' '.join(f"{k} {'ok' if v else 'FAIL'}" for k, v in result.items()), flush=True)
            for k, v in result.items():
                passed, count = totals.get(k, (0, 0))
                totals[k] = (passed + int(v), count + 1)
    print('behaviour: ' + ', '.join(f"{k} {p}/{n}" for k, (p, n) in totals.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
