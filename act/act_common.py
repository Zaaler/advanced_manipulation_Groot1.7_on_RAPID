"""ACT baseline (LeRobot 0.7's ACTPolicy) on a RAPID GR00T training set: shared data and model code.

The baseline sees what GR00T sees and acts as GR00T acts, so that a difference between them is the
model (size, pretraining), not the inputs or the action representation:
  - inputs: the set's wrist video (the cue drawn, for the overlay sets) and observation.state
    (8 or 11 values: arm 6, rail, gripper [, head - fingertips 3]), read from the GR00T set itself
    (scripts/make_training_set.py's output: trimmed, same episodes, same decoded frames);
  - output: a 16-step chunk at 10 Hz of arm joint targets RELATIVE to the observed arm state
    (ur16e_cue_config's ActionRepresentation.RELATIVE) and the absolute gripper target; the
    server adds the state back, so policy_rollout gets absolute targets as from serve.sh.
Differences kept on purpose: images at 240x320 (GR00T scales to 256), ImageNet ResNet-18 instead of
GR00T's VLM, no language input (one task).
"""

import json
import os

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

CHUNK = 16                       # actions per chunk (GR00T's action horizon)
IMAGE_HW = (240, 320)            # network input (H, W)
IMAGE_KEY = 'observation.images.wrist'
ARM = slice(0, 6)                # arm joints: in the state and the action alike
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize(image_rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> IMAGE_HW uint8 RGB (training and serving alike)."""
    return cv2.resize(image_rgb, (IMAGE_HW[1], IMAGE_HW[0]), interpolation=cv2.INTER_AREA)


def read_episode(root: str, info: dict, index: int):
    """(states (T, S), actions (T, 7), frames (T, H, W, 3) uint8 RGB at IMAGE_HW) of one episode."""
    chunk = index // info['chunks_size']
    table = pq.read_table(os.path.join(root, info['data_path'].format(episode_chunk=chunk, episode_index=index)))
    states = np.array(table.column('observation.state').to_pylist(), dtype=np.float32)
    actions = np.array(table.column('action').to_pylist(), dtype=np.float32)
    video = os.path.join(root, info['video_path'].format(episode_chunk=chunk, video_key=IMAGE_KEY, episode_index=index))
    capture, frames = cv2.VideoCapture(video), []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    capture.release()
    if len(frames) != len(states):
        raise ValueError(f"{video}: {len(frames)} frames for {len(states)} rows")
    return states, actions, np.stack(frames)


def load_set(root: str):
    """Every episode of a GR00T set: [(states, actions, frames)], and info.json."""
    with open(os.path.join(root, 'meta', 'info.json')) as f:
        info = json.load(f)
    return [read_episode(root, info, e) for e in range(info['total_episodes'])], info


def relative_chunk(states: np.ndarray, actions: np.ndarray, t: int):
    """(chunk (CHUNK, 7), is_pad (CHUNK,)): actions t..t+15, the arm relative to states[t]; past the
    episode's end the last action repeats, marked as padding (not in the loss)."""
    idx = np.arange(t, t + CHUNK)
    pad = idx >= len(actions)
    chunk = actions[np.minimum(idx, len(actions) - 1)].copy()
    chunk[:, ARM] -= states[t, ARM]
    return chunk, pad


def compute_stats(episodes):
    """Mean and std of the state and of the relative action chunks (every frame's chunk, padding
    excluded), as the normalization's statistics."""
    states = np.concatenate([s for s, _, _ in episodes])
    chunks = []
    for s, a, _ in episodes:
        for t in range(len(s)):
            c, pad = relative_chunk(s, a, t)
            chunks.append(c[~pad])
    chunks = np.concatenate(chunks)
    floor = 1e-4   # a constant dimension (e.g. the rail, held during a pick) must not divide by ~0
    return {'state_mean': states.mean(0), 'state_std': np.maximum(states.std(0), floor),
            'action_mean': chunks.mean(0), 'action_std': np.maximum(chunks.std(0), floor)}


def save_stats(stats, path):
    with open(path, 'w') as f:
        json.dump({k: v.tolist() for k, v in stats.items()}, f, indent=1)


def load_stats(path):
    with open(path) as f:
        return {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}


def image_tensor(frames_uint8: np.ndarray) -> torch.Tensor:
    """(..., H, W, 3) uint8 -> (..., 3, H, W) float, ImageNet-normalized (ResNet-18's pretraining)."""
    x = (frames_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.moveaxis(x, -1, -3).copy())


def make_policy(state_dim: int, device: str, **overrides):
    """LeRobot's ACTPolicy for this embodiment: chunk 16, executed 8 (policy_rollout's k), ImageNet
    ResNet-18. Inputs and outputs are normalized here, not by LeRobot's processors."""
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    config = ACTConfig(
        input_features={
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *IMAGE_HW)),
        },
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        normalization_mapping={'VISUAL': NormalizationMode.IDENTITY, 'STATE': NormalizationMode.IDENTITY,
                               'ACTION': NormalizationMode.IDENTITY},
        chunk_size=CHUNK, n_action_steps=8, device=device, **overrides)
    return ACTPolicy(config)


def predict_absolute(policy, stats, state: np.ndarray, frame_uint8: np.ndarray, device: str) -> np.ndarray:
    """One chunk (CHUNK, 7) of absolute targets (arm, gripper) for one observation; frame at IMAGE_HW."""
    batch = {
        'observation.state': torch.from_numpy((state - stats['state_mean']) / stats['state_std'])[None].float().to(device),
        IMAGE_KEY: image_tensor(frame_uint8)[None].to(device),
    }
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch)[0].float().cpu().numpy()
    chunk = chunk * stats['action_std'] + stats['action_mean']
    chunk[:, ARM] += state[ARM]
    return chunk


def open_loop_mae(policy, stats, episode, device: str):
    """gr00t/eval/open_loop_eval.py's measure (and scripts/hold_still.py's): every CHUNK steps predict
    CHUNK actions from that step's observation; MAE over arm and gripper, whole episode. Returns
    (policy MAE, hold-still MAE)."""
    states, actions, frames = episode
    held = np.c_[states[:, ARM], states[:, 7:8]]
    errors, still = [], []
    for t in range(0, len(actions), CHUNK):
        n = min(CHUNK, len(actions) - t)
        errors.append(np.abs(predict_absolute(policy, stats, states[t], frames[t], device)[:n] - actions[t:t + n]))
        still.append(np.abs(actions[t:t + n] - held[t]))
    return float(np.vstack(errors).mean()), float(np.vstack(still).mean())
