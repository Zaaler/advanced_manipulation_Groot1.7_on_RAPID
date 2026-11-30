#!/usr/bin/env python3
"""Check the recorder's raw sidecars (arpa_vla lerobot_writer RAW_META) before collecting on them.

    python3 scripts/check_raw_episodes.py <dataset_dir> [episode ...]      (default: every raw episode)

Per episode, from the recorded files only:
  pairing     colour frames with a depth frame of the same stamp; repeated and missing depth
  detection   frames where the target screw is detected: class exactly 'screw' (pick.servo.classes),
              the box nearest the head as the pick found it (record servo_xy at head_z; the map target
              when absent) projected with the bundle's camera pose, within MAX_OFF_MM, by phase (hover: before the descent; descent; close: the 5
              frames up to the gripper command), and how old the detection is
  depth       valid depth pixels around the detected screw, by phase
  head z      the head top re-measured from the recorded depth where the pick measured it (/pick_screw:
              the still frames at the end of hover, vs record head_z.hover; /pick_screw_descend, method
              servo_descend: the still frames at the stop height before the final descent, vs
              head_z.near), with the pick's own
              method: servo.head_top_z on the world points under the TCP axis), against the head
              z the pick measured (record head_z.hover; it measured around the axis the servo
              left the TCP on, record servo_xy, from 5 frames), over the last hover frames where
              the camera stood still (bundle pose unchanged), so the bundle pose fits the depth
  servo       the screw's offset from the servo goal pixel at frame 0, in mm at the head's depth,
              against the sideways move the servo then made (record servo_xy - frame-0 TCP), at the
              first frame whose detection is from the hover (bundle stamp >= frame 0's colour): the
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


CLASSES = ('screw',)      # pick.servo.classes
MAX_OFF_MM = 10.0         # a detection farther than this from the target's projection is another screw


def target_box(detections, camera_pose, target, intr):
    """(box [u0, v0, u1, v1], pixels from the target's projection) of the servo's choice, or (None, None)."""
    boxes = [d[1] for d in detections if str(d[0]).lower() in CLASSES]
    if not boxes or not any(camera_pose) or intr is None:
        return None, None
    cam = np.linalg.inv(pose_matrix(camera_pose)) @ np.array([*target[:3], 1.0])
    ref = servo.project(cam[:3], intr)
    if ref is None:
        return None, None
    centers = [servo.bbox_center(b[:2], b[2:]) for b in boxes]
    i, dist = servo.closest_detection(centers, ref)
    return boxes[i], dist


def tip_offset(calib):
    """tip <- camera as a 4x4 (from the record's camera_from_tip), or None."""
    c = calib.get('camera_from_tip') or {}
    if 'translation' not in c:
        return None
    cam_from_tip = np.eye(4)
    cam_from_tip[:3, :3] = quat_matrix(*c['quaternion_xyzw'])
    cam_from_tip[:3, 3] = c['translation']
    return cam_from_tip   # camera <- tip: world <- tip = (world <- camera) @ this


def still_block(rows, frames, min_len=3):
    """The last run of >= min_len consecutive frames in `frames` with depth matched and the bundle's
    camera pose unchanged (0.3 mm, 0.001 in the quaternion)."""
    runs, run = [], []
    for i in frames:
        pose = np.array(rows['camera_pose'][i])
        ok = rows['depth_matched'][i] and pose.any()
        if ok and run and (np.abs(pose[:3] - np.array(rows['camera_pose'][run[-1]][:3])).max() < 0.0003
                           and np.abs(pose[3:] - np.array(rows['camera_pose'][run[-1]][3:])).max() < 0.001):
            run.append(i)
        else:
            if len(run) >= min_len:
                runs.append(run)
            run = [i] if ok else []
    if len(run) >= min_len:
        runs.append(run)
    return runs[-1] if runs else []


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
    # The head as the pick found it (where the servo left the tip, at the measured head height): the
    # map can be > 10 mm off (Screw_31: 13.6 mm), so it is not the reference for which box is the target.
    hz_any = record.get('head_z') or {}
    head_z = hz_any.get('first', hz_any.get('hover'))
    ref = ([*record['servo_xy'], head_z] if record.get('servo_xy') and head_z is not None
           else record.get('target') or [0, 0, 0])
    chosen = [target_box(json.loads(d), rows['camera_pose'][i], ref, intr)
              for i, d in enumerate(rows['detections'])]
    # Keep only detections within MAX_OFF_MM of the target's projection (pixels -> mm at the box's
    # depth): near the close the fingers hide the target and the detector finds a neighbour.
    boxes = []
    for i, (box, dist) in enumerate(chosen):
        if box is not None and intr is not None:
            d = servo.median_roi_depth(depth[i], box[:2], box[2:])
            if d is None or dist * d / intr[0] * 1000 > MAX_OFF_MM:
                box = None
        boxes.append(box)
    # Phases: hover until the descent (the bundle camera drops > 3 mm), descent, close window.
    posed = [i for i in range(n) if any(rows['camera_pose'][i])]
    z0 = rows['camera_pose'][posed[0]][2] if posed else 0.0
    descent = next((i for i in posed if rows['camera_pose'][i][2] < z0 - 0.003), close)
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
        dists = [chosen[i][1] for i in det]
        out.append(f"  {name:8s}  frames {frames[0]}-{frames[-1]}: target screw detected {len(det)}/{len(frames)}"
                   + (f" ({np.median(dists):.0f} px from its projection)" if dists else '')
                   + f", valid depth in its box {100 * np.mean(valid) if valid else 0:.0f}%")
    # Head z at hover, re-measured from the recorded depth with the bundle's camera pose (same stamp only).
    # Where the pick measured, the camera stood still: the last run of frames (depth matched) whose bundle
    # pose is unchanged, so that pose is where every one of these depths was taken. /pick_screw: the end of
    # hover, vs head_z.hover; /pick_screw_descend: the stop height before the final descent, vs head_z.near.
    descend = record.get('method') == 'servo_descend'
    hz = (record.get('head_z') or {}).get('near' if descend else 'hover')
    tip_from_cam = tip_offset(calib)
    # Exact pose for a recorded depth frame: a bundle (any later row) whose frame has that frame's stamp.
    # The bundle pose stored on a row belongs to a frame ~0.5 s older than the row's own.
    pose_at = {rows['bundle_stamp_ns'][i]: rows['camera_pose'][i] for i in range(n) if rows['bundle_stamp_ns'][i]}
    if 'color_camera_pose' in rows:   # recorded from 2026-11-29 20:xx: the TF pose at every colour frame
        pose_at.update({rows['color_stamp_ns'][j]: rows['color_camera_pose'][j] for j in range(n)
                        if any(rows['color_camera_pose'][j])})
    exact = [j for j in range(n) if rows['depth_matched'][j] and rows['color_stamp_ns'][j] in pose_at]
    if descend:
        # The stop height, before the final descent: frames at least 10 mm above the close's height.
        z_close = next((pose_at[rows['color_stamp_ns'][j]][2] for j in reversed(exact) if j <= close), None)
        cand = [j for j in exact if j < close and z_close is not None
                and pose_at[rows['color_stamp_ns'][j]][2] > z_close + 0.010]
        # the last run of >= 3 consecutive frames at one camera height (0.3 mm): the stop, measuring
        runs, run = [], []
        for j in cand:
            if run and j == run[-1] + 1 and abs(pose_at[rows['color_stamp_ns'][j]][2]
                                                 - pose_at[rows['color_stamp_ns'][run[-1]]][2]) < 0.0003:
                run.append(j)
            else:
                if len(run) >= 3:
                    runs.append(run)
                run = [j]
        if len(run) >= 3:
            runs.append(run)
        still = runs[-1] if runs else []
    else:
        hover = [j for j in exact if j in set(phases['hover'])]
        still = [j for j in hover if abs(pose_at[rows['color_stamp_ns'][j]][2]
                                         - pose_at[rows['color_stamp_ns'][hover[-1]]][2]) < 0.0005] if hover else []
    last = np.array(pose_at[rows['color_stamp_ns'][still[-1]]]) if still else None
    axis = record.get('servo_xy')
    if intr and still and axis and tip_from_cam is not None:
        # As the pick: only points below the fingertips (the open tip frame, 2 mm margin).
        tip_z = (pose_matrix(last) @ tip_from_cam)[2, 3]
        clouds = [servo.depth_to_world(depth[j], intr, pose_matrix(pose_at[rows['color_stamp_ns'][j]]))
                  for j in still[-5:]]
        r = servo.head_top_z(np.vstack(clouds), axis, AXIS_RADIUS_M, float(tip_z) - 0.002, 1)
        if r:
            out.append(f"  head z    from {len(still[-5:])} recorded frames with an exact pose: {r[0]:.4f} ({r[1]} points) vs the pick's "
                       f"{'?' if hz is None else f'{hz:.4f}'}" + ('' if hz is None else f" ({(r[0] - hz) * 1000:+.1f} mm)"))
        else:
            out.append('  head z    no depth points under the TCP axis at hover')
    else:
        out.append(f"  head z    not checked ({'no intrinsics' if not intr else 'no servo_xy' if not axis else 'the camera never stood still there'})")
    # The screw's offset from the servo goal at frame 0, in mm at the head's depth, vs the servo's move.
    goal = record.get('servo_goal_px')
    first = rows['color_stamp_ns'][0]
    i0 = next((i for i in phases['hover'] if boxes[i] is not None and rows['bundle_stamp_ns'][i] >= first), None)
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
