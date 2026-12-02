#!/usr/bin/env python3
"""Build a GR00T training set from the arpa_vla recorder's dataset: successful episodes only.

    python scripts/make_training_set.py --source <repo>/data/screw_pick --out ~/groot_data/screw_pick_n25 \
        --n 25 --holdout 3 [--seed 0] [--max-image-age 1.0] [--max-repeat-pct 30] [--trim-still] [--standard-config]

Several sources (`--source A B --n 33 33 --holdout 3 5`) mix datasets with the same layout,
e.g. the centred and the randomized collections: `--n` and `--holdout` give each source's
counts (`--holdout 3 0`: none from the second). A source `<dir>:centred` or `<dir>:randomized`
takes only the episodes whose `randomize` flag says so, for a collection that holds both
(data/screw_pick_depth, 2026-11-29). Each source's held-out episodes are drawn before
any training ones, from that source alone, so with the same seed and filters a source's
holdout is the same in every set built from it; with one source the episodes picked are the
same as before.

The source is never written (the recorder may still be adding to it). The output is two LeRobot
v2.1 datasets, `<out>` (n episodes) and `<out>_holdout` (holdout episodes, never trained on, for
open-loop evaluation), renumbered from 0, each with `manifest.json` mapping its episodes to the
source's. Episodes are picked by a seeded round-robin over screws, so a small set spans the pack
instead of the screws nearest the bin (the collector's order). Stats are not written: run
GR00T's `gr00t/data/stats.py` on each output with the UR16e modality config.

Prints a data report: per-joint ranges, and the share of frames where the arm barely moves.

--cue (2026-11-29; needs the recorder's raw sidecars) adds arpa_vla.target_cue's target cue,
computed causally over the whole source episode before any trim:
    overlay          the wrist video gets a green circle on the tracked screw head and a magenta
                     X where the head shows with the fingertips right above it
    overlay+offset   that, and observation.state gains 3 values (11 in all): the head minus the
                     fingertips in floor_link [m] (modality key "target"; train and serve it with
                     ur16e/ur16e_cue_config.py)
    offset           the 3 state values alone, the wrist video as recorded (2026-11-30: does the
                     depth-derived offset help without the overlay?)
With the same sources, filters and seed, the episodes picked are those of the set built without
--cue, so the variants differ only in their input.

--exclude-screws Screw_A Screw_B ... --train-from <set>/manifest.json (2026-12-01, held-out screws):
the training episodes are exactly that set's, minus every episode on the named screws, and
<out>_holdout is every usable episode on those screws (from all sources), so the new set is a
subset of the old one and its holdout is screws the policy never saw. The screw of an episode is
the target name collect_picks logged for it in <source>/sessions/*.jsonl. --holdout is ignored in
this mode. Below the remaining episodes, sum(--n) of them are taken as the first N of one seeded
order over all of them (covering_order: round-robin over the screws, one episode a screw a round,
centred and randomized alternating), so every N covers as many screws as it can (25 episodes: 25
screws), keeps the ~1:1 centred/randomized mix, and a smaller N is a prefix of a larger one (the
sets nest; 2026-12-02, the data curve with screws held out). The build refuses if a training target lies within 10 mm of a held-out screw.

--standard-config keeps only episodes that start in the arm configuration the cell now plans in
(elbow negative, shoulder pan within +-180 deg: the joint windows of 2026-11-27). 12 early
successes start elbow-flipped or with the pan wrapped by 360 deg: the same picture with joint
states far from the rest, and both of Screw_32's successes among them.

--trim-still drops the frames where the arm barely moves and the gripper does not change
(~70% of a recorded episode: the expert waiting on its depth measurements and detections).
Kept untrimmed, they hide what starts the descent: the first rollout (2026-11-28, Screw_32) never
descended, and offline the policy predicted the descent only once it had begun. Each kept
frame's arm action becomes the arm state of the next kept frame, and its gripper action the
target in effect just before it, so actions stay "where the arm is next"; the first frame (the
hover start) is always kept; timestamps are renumbered at the dataset's rate and the video is
re-encoded from the kept frames (the recorder's settings: H.264, CRF 18, keyframe every second).
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

STILL_RAD = 1e-3   # an arm action within this of the state on every joint counts as "barely moves"
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3', 'rail', 'gripper']


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def episode_files(root, info, index):
    chunk = index // info['chunks_size']
    data = os.path.join(root, info['data_path'].format(episode_chunk=chunk, episode_index=index))
    video = os.path.join(root, info['video_path'].format(episode_chunk=chunk, video_key='observation.images.wrist',
                                                         episode_index=index))
    return data, video


RANDOMIZE_FILTERS = {'centred': False, 'randomized': True}


def screw_names(root):
    """episode_id -> the screw name collect_picks logged for it (<root>/sessions/*.jsonl)."""
    names = {}
    sessions = os.path.join(root, 'sessions')
    for name in sorted(os.listdir(sessions)) if os.path.isdir(sessions) else []:
        if name.endswith('.jsonl'):
            for trial in load_jsonl(os.path.join(sessions, name)):
                if trial.get('episode_id'):
                    names[trial['episode_id']] = trial.get('target')
    return names


def parse_source(spec):
    """'<dir>[:centred|:randomized]' -> (absolute dir, randomize flag wanted or None)."""
    path, _, kind = spec.rpartition(':')
    if not path or kind not in RANDOMIZE_FILTERS:
        path, kind = spec, None
    return os.path.abspath(os.path.expanduser(path)), RANDOMIZE_FILTERS.get(kind)


def eligible(root, args, randomize=None):
    """Successful source episodes with both files present and acceptable images, and with
    `randomize` (if given) matching the episode's flag: (info, [(root, index, record)], skipped)."""
    info = load_json(os.path.join(root, 'meta', 'info.json'))
    records = load_json(os.path.join(root, 'meta', 'arpa_episodes.json'))
    out, skipped = [], defaultdict(int)
    for key, rec in records.items():
        index = int(key)
        if rec.get('label') != 'success':
            continue
        if randomize is not None and bool(rec.get('randomize')) != randomize:
            continue
        data, video = episode_files(root, info, index)
        if not (os.path.exists(data) and os.path.exists(video)):
            skipped['files missing (still being written?)'] += 1
            continue
        if args.standard_config and not standard_config(data):
            skipped['not the standard arm configuration'] += 1
            continue
        if args.max_image_age is not None and (rec.get('image_max_age_s') or 0) > args.max_image_age:
            skipped[f'image gap over {args.max_image_age} s'] += 1
            continue
        if args.max_repeat_pct is not None and rec.get('length') and \
                100.0 * (rec.get('image_repeats') or 0) / rec['length'] > args.max_repeat_pct:
            skipped[f'repeated images over {args.max_repeat_pct}%'] += 1
            continue
        out.append((root, index, rec))
    return info, sorted(out, key=lambda e: e[1]), dict(skipped)


def standard_config(data_path) -> bool:
    """The episode starts elbow negative with the shoulder pan within +-180 deg (see above)."""
    first = pq.read_table(data_path).column('observation.state')[0].as_py()
    return first[2] < 0 and abs(first[0]) <= np.pi


def spread_sample(episodes, count, rng):
    """Up to `count` episodes, round-robin over screws (by target position), seeded."""
    by_screw = defaultdict(list)
    for episode in episodes:
        target = tuple(round(v, 2) for v in (episode[2].get('target') or [0, 0, 0])[:2])
        by_screw[target].append(episode)
    screws = sorted(by_screw)
    rng.shuffle(screws)
    for group in by_screw.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < count and any(by_screw[s] for s in screws):
        for s in screws:
            if by_screw[s] and len(picked) < count:
                picked.append(by_screw[s].pop())
    return sorted(picked, key=lambda e: (e[0], e[1]))


def covering_order(episodes, rng):
    """All `episodes` in one seeded order whose every prefix covers as many screws as it can: round-robin
    over the screws (shuffled), one episode a screw a round; within a screw, centred and randomized
    alternate globally (a screw without the kind due gives the other), so a prefix keeps ~1:1."""
    by_screw = defaultdict(lambda: {False: [], True: []})
    for episode in episodes:
        target = tuple(round(v, 2) for v in (episode[2].get('target') or [0, 0, 0])[:2])
        by_screw[target][bool(episode[2].get('randomize'))].append(episode)
    screws = sorted(by_screw)
    rng.shuffle(screws)
    for kinds in by_screw.values():
        for group in kinds.values():
            group.sort(key=lambda e: (e[0], e[1]))
            rng.shuffle(group)
    order, due = [], False
    while any(by_screw[s][False] or by_screw[s][True] for s in screws):
        for s in screws:
            kinds = by_screw[s]
            kind = due if kinds[due] else (not due)
            if kinds[kind]:
                order.append(kinds[kind].pop())
                due = not due
    return order


def kept_frames(states, actions):
    """Indices --trim-still keeps: the first frame, frames where the arm moves, and frames
    where the gripper target changes or its fingers move."""
    n = len(states)
    moving = np.any(np.abs(actions[:, :6] - states[:, :6]) >= STILL_RAD, axis=1)
    target_change = np.r_[False, np.abs(np.diff(actions[:, 6])) > 1e-3]
    fingers_move = np.r_[np.abs(np.diff(states[:, 7])) > 2e-3, False]
    keep = moving | target_change | fingers_move
    keep[0] = True
    return np.flatnonzero(keep) if n else np.array([], dtype=int)


def trimmed_actions(states, actions, kept):
    """Actions for the kept frames: arm = the next kept frame's arm state, gripper = the target in
    effect just before it (the last kept frame keeps its own action)."""
    out = actions[kept].copy()
    for j in range(len(kept) - 1):
        out[j, :6] = states[kept[j + 1], :6]
        out[j, 6] = actions[kept[j + 1] - 1, 6]
    return out


REPO_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CUE_STATE_NAMES = ['target_dx', 'target_dy', 'target_dz']


def source_cues(root, info, index, rec):
    """arpa_vla.target_cue's cue at every frame of a source episode (from its raw sidecars)."""
    for pkg in ('arpa_vla', 'arpa_helper_tools'):
        path = os.path.join(REPO_SRC, pkg)
        if path not in sys.path:
            sys.path.insert(0, path)
    from arpa_vla import target_cue
    from arpa_vla.lerobot_writer import RAW_DEPTH_PATH, RAW_FRAMES_PATH, decode_depth
    chunk = index // info['chunks_size']
    rows = pq.read_table(os.path.join(root, RAW_FRAMES_PATH.format(episode_chunk=chunk, episode_index=index))).to_pydict()
    cal = rec['calibration']
    depths = decode_depth(os.path.join(root, RAW_DEPTH_PATH.format(episode_chunk=chunk, episode_index=index)),
                          int(cal['height']), int(cal['width']))
    if len(depths) != len(rows['frame_index']):
        sys.exit(f"episode {index} of {root}: {len(depths)} depth frames for {len(rows['frame_index'])} rows")
    cues, updates = target_cue.episode_cues(rows, rec['target'], cal, depths)
    if updates == 0:
        sys.exit(f"episode {index} of {root}: the screw was never tracked")
    return cues, target_cue.draw


def write_video(src, dst, frames, fps, paint=None):
    """Re-encode `frames` (indices) of the video `src` to `dst` with the recorder's settings;
    `paint(k, rgb)`, if given, returns the frame to write for source frame k."""
    from torchcodec.decoders import VideoDecoder   # GR00T's venv (README: run this script there)
    decoder = VideoDecoder(src)
    height, width = decoder[0].shape[1:]
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
           '-crf', '18', '-pix_fmt', 'yuv420p', '-r', str(fps), '-g', str(fps), dst]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for k in frames:
        rgb = decoder[int(k)].permute(1, 2, 0).contiguous().numpy()
        if paint is not None:
            rgb = paint(int(k), rgb)
        proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit(f"ffmpeg failed on {src}: {proc.stderr.read().decode(errors='replace')}")


def write_dataset(info, episodes, out, trim=False, cue=None):
    """Copy `episodes` [(root, index, record)] into a fresh LeRobot v2.1 dataset at `out`,
    renumbered; with `trim`, only kept_frames() of each; with `cue` ('overlay' or
    'overlay+offset' or 'offset'), the target cue (see above)."""
    if os.path.exists(out):
        sys.exit(f"{out} exists; remove it or choose another --out")
    os.makedirs(os.path.join(out, 'meta'))
    root = episodes[0][0]   # meta files: the sources share them (same recorder)
    tasks = load_jsonl(os.path.join(root, 'meta', 'tasks.jsonl'))
    lengths, manifest, frame_index, states, actions = [], [], 0, [], []
    for new_index, (source, source_index, rec) in enumerate(episodes):
        data_src, video_src = episode_files(source, info, source_index)
        data_dst, video_dst = episode_files(out, info, new_index)
        os.makedirs(os.path.dirname(data_dst), exist_ok=True)
        os.makedirs(os.path.dirname(video_dst), exist_ok=True)
        table = pq.read_table(data_src)
        source_length = table.num_rows
        kept = np.arange(source_length)
        if cue:
            cues, draw = source_cues(source, info, source_index, rec)
            if len(cues) != source_length:
                sys.exit(f"episode {source_index}: {len(cues)} raw rows for {source_length} frames")
        if trim:
            st = np.array(table.column('observation.state').to_pylist(), dtype=np.float64)
            ac = np.array(table.column('action').to_pylist(), dtype=np.float64)
            kept = kept_frames(st, ac)
            table = table.take(pa.array(kept))
            table = table.set_column(table.schema.get_field_index('action'), 'action',
                                     pa.array(trimmed_actions(st, ac, kept).astype(np.float32).tolist(),
                                              type=table.schema.field('action').type))
            fps = info['fps']
            table = table.set_column(table.schema.get_field_index('timestamp'), 'timestamp',
                                     pa.array((np.arange(len(kept)) / fps).astype(np.float32)))
            table = table.set_column(table.schema.get_field_index('frame_index'), 'frame_index',
                                     pa.array(np.arange(len(kept), dtype=np.int64)))
        if cue in ('overlay+offset', 'offset'):
            state = np.array(table.column('observation.state').to_pylist(), dtype=np.float64)
            offset = np.array([cues[k]['offset_m'] for k in kept])
            table = table.set_column(table.schema.get_field_index('observation.state'), 'observation.state',
                                     pa.array(np.hstack([state, offset]).astype(np.float32).tolist(),
                                              type=table.schema.field('observation.state').type))
        n = table.num_rows
        table = table.set_column(table.schema.get_field_index('episode_index'), 'episode_index',
                                 pa.array(np.full(n, new_index, dtype=np.int64)))
        table = table.set_column(table.schema.get_field_index('index'), 'index',
                                 pa.array(np.arange(frame_index, frame_index + n, dtype=np.int64)))
        pq.write_table(table, data_dst)
        if cue and cue != 'offset':
            write_video(video_src, video_dst, kept, info['fps'], paint=lambda k, rgb: draw(rgb, cues[k]))
        elif trim:
            write_video(video_src, video_dst, kept, info['fps'])
        else:
            shutil.copy2(video_src, video_dst)
        states.append(np.array(table.column('observation.state').to_pylist(), dtype=np.float64))
        actions.append(np.array(table.column('action').to_pylist(), dtype=np.float64))
        lengths.append(n)
        frame_index += n
        manifest.append({'episode_index': new_index, 'source': source, 'source_episode_index': source_index,
                         'episode_id': rec.get('episode_id'), 'target': rec.get('target'), 'length': n,
                         'source_length': source_length})
    with open(os.path.join(out, 'meta', 'episodes.jsonl'), 'w') as f:
        for new_index, n in enumerate(lengths):
            f.write(json.dumps({'episode_index': new_index, 'tasks': [t['task'] for t in tasks], 'length': n}) + '\n')
    shutil.copy2(os.path.join(root, 'meta', 'tasks.jsonl'), os.path.join(out, 'meta', 'tasks.jsonl'))
    modality = load_json(os.path.join(root, 'meta', 'modality.json'))
    new_info = dict(info, total_episodes=len(lengths), total_frames=frame_index, total_videos=len(lengths),
                    total_chunks=max(1, (len(lengths) - 1) // info['chunks_size'] + 1),
                    splits={'train': f'0:{len(lengths)}'})
    if cue in ('overlay+offset', 'offset'):
        width = info['features']['observation.state']['shape'][0]
        modality['state']['target'] = {'start': width, 'end': width + len(CUE_STATE_NAMES)}
        feature = dict(info['features']['observation.state'], shape=[width + len(CUE_STATE_NAMES)],
                       names=list(info['features']['observation.state']['names']) + CUE_STATE_NAMES)
        new_info['features'] = dict(info['features'], **{'observation.state': feature})
    with open(os.path.join(out, 'meta', 'modality.json'), 'w') as f:
        json.dump(modality, f, indent=2)
    with open(os.path.join(out, 'meta', 'info.json'), 'w') as f:
        json.dump(new_info, f, indent=2)
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump({'sources': sorted({e[0] for e in episodes}), 'trim_still': trim, 'cue': cue,
                   'episodes': manifest}, f, indent=2)
    return np.vstack(states), np.vstack(actions)


def report(name, states, actions):
    still = np.all(np.abs(actions[:, :6] - states[:, :6]) < STILL_RAD, axis=1)
    print(f"{name}: {len(states)} frames; arm barely moving (every joint < {STILL_RAD} rad per step): "
          f"{100 * still.mean():.0f}% of frames")
    for j, joint in enumerate(JOINTS):
        lo, hi = states[:, j].min(), states[:, j].max()
        unit = 'm' if joint == 'rail' else ('' if joint == 'gripper' else 'deg')
        if unit == 'deg':
            lo, hi = np.degrees(lo), np.degrees(hi)
        print(f"  {joint:<14} {lo:9.2f} .. {hi:9.2f} {unit}")
    for j, name in enumerate(CUE_STATE_NAMES[:max(0, states.shape[1] - len(JOINTS))], len(JOINTS)):
        print(f"  {name:<14} {1000 * states[:, j].min():9.2f} .. {1000 * states[:, j].max():9.2f} mm")


def held_out_screws(sources, screws, manifest_path):
    """(holdout, train) for --exclude-screws: train = the manifest's episodes off those screws,
    holdout = every usable episode on them."""
    screws = set(screws)
    usable = {(e[0], e[1]): e for _, episodes in sources for e in episodes}
    names = {}
    for root in {key[0] for key in usable}:
        names.update(screw_names(root))
    screw_of = {key: names.get(e[2].get('episode_id')) for key, e in usable.items()}
    unknown = screws - set(screw_of.values())
    if unknown:
        sys.exit(f"no usable episode on {sorted(unknown)} (names from <source>/sessions)")
    manifest = load_json(os.path.expanduser(manifest_path))
    wanted = {(os.path.abspath(m['source']), m['source_episode_index']) for m in manifest['episodes']}
    missing = wanted - set(usable)
    if missing:
        sys.exit(f"{len(missing)} of {manifest_path}'s episodes are not usable with these filters: "
                 f"{sorted(missing)[:5]}")
    holdout = [usable[k] for k in sorted(usable) if screw_of[k] in screws]
    train = [usable[k] for k in sorted(wanted) if screw_of[k] not in screws]
    held_xy = [e[2]['target'][:2] for e in holdout]
    close = [(screw_of[(e[0], e[1])], e[1]) for e in train
             if any(np.hypot(*np.subtract(e[2]['target'][:2], xy)) < 0.010 for xy in held_xy)]
    if close:
        sys.exit(f"training episodes within 10 mm of a held-out screw: {close}")
    print(f"held out {sorted(screws)}: {len(holdout)} episodes to the holdout; "
          f"{len(train)} of the manifest's {len(wanted)} train")
    return holdout, train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, nargs='+',
                   help="the recorder's dataset_dir(s), each optionally :centred or :randomized")
    p.add_argument('--out', required=True, help='training set path (the holdout goes to <out>_holdout)')
    p.add_argument('--n', type=int, required=True, nargs='+', help='training episodes, one count per source')
    p.add_argument('--holdout', type=int, nargs='+', default=[3], help='held-out episodes per source')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-image-age', type=float, default=None, help='skip episodes with a longer image gap (s)')
    p.add_argument('--max-repeat-pct', type=float, default=None, help='skip episodes with more repeated images (%%)')
    p.add_argument('--trim-still', action='store_true', help='drop the frames where nothing moves (see above)')
    p.add_argument('--standard-config', action='store_true', help='only episodes in the current arm configuration')
    p.add_argument('--cue', choices=['overlay', 'overlay+offset', 'offset'], default=None, help='add the target cue (see above)')
    p.add_argument('--exclude-screws', nargs='+', default=None, help='hold these screws out (see above)')
    p.add_argument('--train-from', default=None, help="with --exclude-screws: an existing set's manifest.json")
    args = p.parse_args()
    if bool(args.exclude_screws) != bool(args.train_from):
        sys.exit('--exclude-screws and --train-from go together')

    if len(args.n) != len(args.source):
        sys.exit(f"give one --n per --source ({len(args.source)} sources, {len(args.n)} counts)")
    sources = []
    for source in args.source:
        root, randomize = parse_source(source)
        info, episodes, skipped = eligible(root, args, randomize)
        print(f"{len(episodes)} usable successful episodes in {source}" + (f"; skipped: {skipped}" if skipped else ''))
        sources.append((info, episodes))
    info = sources[0][0]
    if len(args.holdout) > len(sources):
        sys.exit('give at most one --holdout per --source')
    holdouts = args.holdout + [0] * (len(sources) - len(args.holdout))
    holdout, train = [], []
    if args.exclude_screws:
        holdout, train = held_out_screws(sources, args.exclude_screws, args.train_from)
        total = sum(args.n)
        if total < len(train):
            train = sorted(covering_order(train, random.Random(args.seed))[:total], key=lambda e: (e[0], e[1]))
        kinds = sum(bool(e[2].get('randomize')) for e in train)
        screws = len({tuple(round(v, 2) for v in e[2]['target'][:2]) for e in train})
        print(f"training: {len(train)} episodes ({len(train) - kinds} centred, {kinds} randomized) on {screws} screws")
        sources = []
    for (_, episodes), count, held_count in zip(sources, args.n, holdouts):
        # One generator per source, seeded alike: a source's draws do not depend on the others.
        rng = random.Random(args.seed)
        held = spread_sample(episodes, held_count, rng) if held_count else []
        keys = {(e[0], e[1]) for e in held}
        picked = spread_sample([e for e in episodes if (e[0], e[1]) not in keys], count, rng)
        if len(picked) < count:
            sys.exit(f"only {len(picked)} episodes left for training in {episodes[0][0] if episodes else '?'} "
                     f"after {len(held)} held out; asked for {count}")
        holdout += held
        train += picked
    out = os.path.expanduser(args.out)
    report('train', *write_dataset(info, train, out, args.trim_still, args.cue))
    if holdout:
        report('holdout', *write_dataset(info, holdout, out + '_holdout', args.trim_still, args.cue))
    print(f"wrote {out} ({len(train)} episodes from {len({tuple(r.get('target', [])[:2]) for _, _, r in train})} screws)"
          + (f" and {out}_holdout ({len(holdout)})" if holdout else ''))


if __name__ == '__main__':
    main()
