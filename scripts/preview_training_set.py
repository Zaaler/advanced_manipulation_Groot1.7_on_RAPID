#!/usr/bin/env python3
"""One picture per episode of a built training set (make_training_set.py), to look for defects
before training on it. Run in GR00T's venv:

    python scripts/preview_training_set.py ~/groot_data/D_rgb101 [--episodes 0 7 42 | --n 5] [--seed 0]

Per episode, <set>/preview/episode_NNNNNN.png:
  top     8 frames spread over the episode (as the model sees them: the cue drawn if the set has
          one), each with its frame index and gripper target, plus the frame where the gripper
          target first rises (the close) and the last frame
  middle  the 6 arm joints: state (line) and action (dots); an action is the next frame's state,
          so the dots should sit on the line one frame ahead; a gap or a jump is a defect
  bottom  gripper state and target; for an 11-value set, the head - fingertips offset [mm],
          which should run down to about 0 in x and y before the close
Prints a line per episode with what it checked: length, a non-finite or out-of-range value, an
action not matching the next state (beyond the trim's join), offset at the close.
"""

import argparse
import glob
import json
import os
import random

import numpy as np
import pyarrow.parquet as pq

ARM = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']


def load(dataset, i):
    info = json.load(open(os.path.join(dataset, 'meta', 'info.json')))
    chunk = i // info['chunks_size']
    data = pq.read_table(os.path.join(dataset, info['data_path'].format(episode_chunk=chunk, episode_index=i)))
    video = os.path.join(dataset, info['video_path'].format(episode_chunk=chunk, video_key='observation.images.wrist',
                                                            episode_index=i))
    return (np.array(data.column('observation.state').to_pylist(), dtype=float),
            np.array(data.column('action').to_pylist(), dtype=float), video, info)


def checks(states, actions, n_video):
    notes = []
    if len(states) != n_video:
        notes.append(f"{len(states)} rows but {n_video} video frames")
    if not (np.isfinite(states).all() and np.isfinite(actions).all()):
        notes.append('non-finite values')
    if (actions[:, 6] < -0.01).any() or (actions[:, 6] > 1.01).any():
        notes.append('gripper target outside 0..1')
    step = np.abs(actions[:-1, :6] - states[1:, :6]).max(axis=1) if len(states) > 1 else np.zeros(0)
    bad = np.flatnonzero(step > 1e-3)
    if len(bad):
        notes.append(f"action != next state at {len(bad)} frames (worst {np.degrees(step.max()):.2f} deg)")
    jump = np.abs(np.diff(states[:, :6], axis=0)).max(axis=1) if len(states) > 1 else np.zeros(0)
    if len(jump) and jump.max() > np.radians(3):
        notes.append(f"state jumps {np.degrees(jump.max()):.1f} deg in one frame (frame {int(jump.argmax()) + 1})")
    return notes


def close_frame(actions):
    up = np.flatnonzero(actions[:, 6] > actions[0, 6] + 0.2)
    return int(up[0]) if len(up) else None


def preview(dataset, i, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from torchcodec.decoders import VideoDecoder
    states, actions, video, info = load(dataset, i)
    decoder = VideoDecoder(video)
    n = len(decoder)
    close = close_frame(actions)
    picks = sorted(set([int(round(x)) for x in np.linspace(0, n - 1, 8)] + ([close] if close is not None else [])))
    notes = checks(states, actions, n)
    cue = states.shape[1] > 8

    rows = 4 if cue else 3
    fig = plt.figure(figsize=(3.2 * len(picks), 2.6 + 2.2 * (rows - 1)))
    gs = fig.add_gridspec(rows, len(picks), height_ratios=[2.6] + [2.2] * (rows - 1))
    for c, k in enumerate(picks):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(decoder[k].permute(1, 2, 0).numpy())
        ax.set_title(f"{k}{' close' if k == close else ''}  g={actions[k, 6]:.2f}", fontsize=8)
        ax.axis('off')
    t = np.arange(len(states))
    ax = fig.add_subplot(gs[1, :])
    for j, name in enumerate(ARM):
        line, = ax.plot(t, np.degrees(states[:, j] - states[0, j]), lw=1, label=name)
        ax.plot(t[:-1] + 1, np.degrees(actions[:-1, j] - states[0, j]), '.', ms=2, color=line.get_color())
    ax.set_ylabel('joint - start [deg]')
    ax.legend(fontsize=6, ncol=6, loc='upper left')
    ax = fig.add_subplot(gs[2, :])
    ax.plot(t, states[:, 7], label='gripper state')
    ax.plot(t, actions[:, 6], label='gripper target')
    if close is not None:
        ax.axvline(close, color='k', lw=0.5)
    ax.set_ylabel('gripper')
    ax.legend(fontsize=6)
    if cue:
        ax = fig.add_subplot(gs[3, :])
        for j, name in enumerate(['dx', 'dy', 'dz']):
            ax.plot(t, 1000 * states[:, 8 + j], label=name)
        ax.axhline(0, color='k', lw=0.5)
        if close is not None:
            ax.axvline(close, color='k', lw=0.5)
        ax.set_ylabel('head - tips [mm]')
        ax.set_xlabel('frame')
        ax.legend(fontsize=6)
        if close is not None:
            o = 1000 * states[max(close - 1, 0), 8:11]
            notes.append(f"offset before the close ({o[0]:+.1f}, {o[1]:+.1f}, {o[2]:+.1f}) mm")
    manifest = os.path.join(dataset, 'manifest.json')
    src = ''
    if os.path.exists(manifest):
        m = json.load(open(manifest))['episodes'][i]
        src = f"source #{m['source_episode_index']} target {[round(v, 3) for v in (m.get('target') or [])[:2]]}"
    fig.suptitle(f"{os.path.basename(dataset.rstrip('/'))} episode {i}: {n} frames, {src}", fontsize=10)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'episode_{i:06d}.png')
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path, n, notes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset')
    p.add_argument('--episodes', type=int, nargs='*')
    p.add_argument('--n', type=int, default=5, help='episodes to draw at random (without --episodes)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    dataset = os.path.expanduser(args.dataset)
    total = json.load(open(os.path.join(dataset, 'meta', 'info.json')))['total_episodes']
    eps = args.episodes if args.episodes else sorted(random.Random(args.seed).sample(range(total), min(args.n, total)))
    for i in eps:
        path, n, notes = preview(dataset, i, os.path.join(dataset, 'preview'))
        print(f"episode {i}: {n} frames -> {path}" + (f"; {'; '.join(notes)}" if notes else '; no defects found'))


if __name__ == '__main__':
    main()
