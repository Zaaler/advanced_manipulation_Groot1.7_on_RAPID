#!/usr/bin/env python3
"""Check the recorder's raw sidecars (arpa_vla lerobot_writer RAW_META) before collecting on them.

    python3 scripts/check_raw_episodes.py <dataset_dir> [episode ...]      (default: every raw episode)

Per episode, from the recorded files only:
  pairing     colour frames with a depth frame of the same stamp; repeated and missing depth
  detection   frames with a screw detection, by phase (hover: before the descent; descent;
              close: the 5 frames up to the gripper command), and how old the detection is
  depth       valid depth pixels around the detected screw, by phase
  head z      the head top re-measured from the recorded depth at the hover frames (the pick's own
              method: servo.head_top_z on the world points under the TCP axis), against the head
              z the pick measured (record head_z.hover; it measured around the axis the servo
              left the TCP on, record servo_xy, from 5 frames): should agree within ~1 mm
  servo       the screw's offset from the servo goal pixel at frame 0, in mm at the head's depth,
              against the sideways move the servo then made (record servo_xy - frame-0 TCP): the
              overlay / head-offset input is only useful if these agree

Needs numpy and pyarrow (GR00T's venv, or the container) and ffmpeg.
"""

import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'arpa_helper_tools'))   # servo.py: pure numpy
sys.path.insert(0, os.path.join(HERE, '..', '..', 'arpa_vla'))
from arpa_helper_tools import servo  # noqa: E402
from arpa_vla.lerobot_writer import RAW_DEPTH_PATH, RAW_FRAMES_PATH, decode_depth  # noqa: E402

AXIS_RADIUS_M = 0.005     # pick.depth.axis_radius_m (skill_server_node default)


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(pose):
    t = np.eye(4)
    t[:3, :3] = quat_matrix(*pose[3:7])
    t[:3, 3] = pose[:3]
    return t


def screw_box(detections):
    """The most confident screw box [u0, v0, u1, v1], or None."""
    screws = [d for d in detections if 'screw' in str(d[0]).lower()]
    return max(screws, key=lambda d: d[2])[1] if screws else None


def check(root, index, record, info):
    chunk = index // info['chunks_size']
    rows = pq.read_table(os.path.join(root, RAW_FRAMES_PATH.format(episode_chunk=chunk, episode_index=index))).to_pydict()
    calib = record.get('calibration') or {}
    height, width = calib.get('height', 480), calib.get('width', 640)
    depth = decode_depth(os.path.join(root, RAW_DEPTH_PATH.format(episode_chunk=chunk, episode_index=index)),
                         height, width)
    data = pq.read_table(os.path.join(root, info['data_path'].format(episode_chunk=chunk, episode_index=index)))
    actions = np.array(data.column('action').to_pylist())
    n = len(rows['frame_index'])
    close = next((i for i in range(1, n) if actions[i, 6] >= 0.85 > actions[i - 1, 6]), n - 1)
    gaps = [rows['color_stamp_ns'][i] - rows['bundle_stamp_ns'][i] for i in range(n) if rows['bundle_stamp_ns'][i]]
    out = [f"episode {index} ({record.get('label')}, {n} frames, close at {close}):"]
    matched = sum(rows['depth_matched'])
    out.append(f"  pairing   {matched}/{n} matched ({100 * matched / n:.0f}%), "
               f"{sum(rows['depth_repeated'])} repeated, {n - matched - sum(rows['depth_repeated'])} missing")
    if gaps:
        out.append(f"  bundle    age at the colour frame: median {np.median(gaps) / 1e6:.0f} ms, "
                   f"max {max(gaps) / 1e6:.0f} ms")
    k = calib.get('k')
    intr = servo.intrinsics_from_k(k) if k else None
    boxes = [screw_box(json.loads(d)) for d in rows['detections']]
    # Phases: hover until the descent (the bundle camera drops > 3 mm), descent, close window.
    z0 = rows['camera_pose'][0][2]
    descent = next((i for i in range(n) if rows['camera_pose'][i][2] < z0 - 0.003 and rows['bundle_stamp_ns'][i]), close)
    phases = {'hover': range(0, descent), 'descent': range(descent, max(descent, close - 5)),
              'close': range(max(0, close - 5), close + 1)}
    for name, frames in phases.items():
        frames = list(frames)
        if not frames:
            continue
        det = [i for i in frames if boxes[i] is not None]
        valid = []
        for i in det:
            u0, v0, u1, v1 = (int(round(v)) for v in boxes[i])
            roi = depth[i, max(0, v0):v1, max(0, u0):u1]
            valid.append((roi > 0).mean() if roi.size else 0.0)
        out.append(f"  {name:8s}  frames {frames[0]}-{frames[-1]}: screw detected {len(det)}/{len(frames)}, "
                   f"valid depth in its box {100 * np.mean(valid) if valid else 0:.0f}%")
    # Head z at hover, re-measured from the recorded depth with the bundle's camera pose (same stamp only).
    hz = (record.get('head_z') or {}).get('hover')
    same = [i for i in phases['hover'] if rows['bundle_stamp_ns'][i] == rows['depth_stamp_ns'][i] != 0]
    axis = record.get('servo_xy')
    if intr and same and axis:
        # The last hover frames: the servo has finished, the TCP is over the head (as when the pick measured).
        clouds = [servo.depth_to_world(depth[i], intr, pose_matrix(rows['camera_pose'][i])) for i in same[-5:]]
        r = servo.head_top_z(np.vstack(clouds), axis, AXIS_RADIUS_M, float(rows['camera_pose'][same[-1]][2]), 1)
        if r:
            out.append(f"  head z    from the recording {r[0]:.4f} ({r[1]} points) vs the pick's "
                       f"{'?' if hz is None else f'{hz:.4f}'}" + ('' if hz is None else f" ({(r[0] - hz) * 1000:+.1f} mm)"))
        else:
            out.append('  head z    no depth points under the TCP axis at hover')
    else:
        out.append(f"  head z    not checked ({'no intrinsics' if not intr else 'no servo_xy' if not axis else 'no hover frame whose bundle has the depth stamp'})")
    # The screw's offset from the servo goal at frame 0, in mm at the head's depth, vs the servo's move.
    goal = record.get('servo_goal_px')
    i0 = next((i for i in phases['hover'] if boxes[i] is not None), None)
    if intr and goal and i0 is not None and record.get('servo_xy'):
        u0, v0, u1, v1 = boxes[i0]
        d = servo.median_roi_depth(depth[i0], (u0, v0), (u1, v1))
        if d:
            c = servo.bbox_center((u0, v0), (u1, v1))
            off = servo.backproject(c, d, intr) - servo.backproject(goal, d, intr)
            cam = pose_matrix(rows['camera_pose'][i0])[:3, :3]
            off_world = cam @ off
            tcp0 = np.array(record['target'][:2]) + np.array(record.get('lateral_offset_m') or [0, 0])
            moved = np.array(record['servo_xy']) - tcp0
            out.append(f"  servo     frame {i0}: screw {np.round(off_world[:2] * 1000, 1).tolist()} mm from the goal "
                       f"(|{np.hypot(*off_world[:2]) * 1000:.1f}|); the servo moved {np.round(moved * 1000, 1).tolist()} mm "
                       f"(|{np.hypot(*moved) * 1000:.1f}|)")
    return '\n'.join(out)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = os.path.abspath(os.path.expanduser(sys.argv[1]))
    info = json.load(open(os.path.join(root, 'meta', 'info.json')))
    records = {int(k): v for k, v in json.load(open(os.path.join(root, 'meta', 'arpa_episodes.json'))).items()}
    wanted = [int(a) for a in sys.argv[2:]] or sorted(i for i, r in records.items() if r.get('raw'))
    if not wanted:
        sys.exit('no episodes with raw sidecars')
    for i in wanted:
        print(check(root, i, records[i], info))


if __name__ == '__main__':
    main()
