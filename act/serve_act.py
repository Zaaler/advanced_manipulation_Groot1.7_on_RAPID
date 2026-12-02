#!/usr/bin/env python3
"""Serve an ACT checkpoint to arpa_vla's policy_rollout with GR00T's wire protocol, so the rollout
side does not change (arpa_vla/policy_client.py): ZMQ REP on 127.0.0.1, msgpack with msgpack-numpy,
endpoints "ping" and "get_action"; the reply [action, info] with action["arm"] (1, 16, 6) absolute
joint targets [rad] and action["gripper"] (1, 16, 1).

    act/serve_act.sh <run>/checkpoint-<step> [port=5557]
"""

import argparse
import json
import os
import sys
import time

import msgpack
import msgpack_numpy
import numpy as np
import torch
import zmq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_common as ac  # noqa: E402


def observation_arrays(obs):
    """policy_client.observation() -> (state (8 or 11,), frame 480x640x3 uint8 RGB)."""
    parts = obs['state']
    keys = ['arm', 'rail', 'gripper'] + (['target'] if 'target' in parts else [])
    state = np.concatenate([np.asarray(parts[k], dtype=np.float32).reshape(-1) for k in keys])
    frame = np.asarray(obs['video']['wrist'])[0, 0]
    return state, frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint')
    p.add_argument('--port', type=int, default=5557)
    args = p.parse_args()
    device = 'cuda'
    ckpt = os.path.expanduser(args.checkpoint)
    with open(os.path.join(ckpt, 'run.json')) as f:
        state_dim = json.load(f)['state_dim']
    stats = ac.load_stats(os.path.join(ckpt, 'stats.json'))
    policy = ac.make_policy(state_dim, device).to(device)
    policy.load_state_dict(torch.load(os.path.join(ckpt, 'policy.pt'), map_location=device))
    policy.eval()
    socket = zmq.Context().socket(zmq.REP)
    socket.bind(f'tcp://127.0.0.1:{args.port}')
    print(f"ACT {ckpt} (state {state_dim}) on 127.0.0.1:{args.port}", flush=True)
    while True:
        request = msgpack.unpackb(socket.recv(), object_hook=msgpack_numpy.decode, raw=False)
        try:
            if request.get('endpoint') == 'ping':
                reply = {'status': 'ok'}
            elif request.get('endpoint') == 'get_action':
                t = time.time()
                state, frame = observation_arrays(request['data']['observation'])
                if len(state) != state_dim:
                    raise ValueError(f"state has {len(state)} values; this checkpoint takes {state_dim}"
                                     " (the cue sets need policy_rollout --cue overlay+offset or offset)")
                chunk = ac.predict_absolute(policy, stats, state, ac.resize(frame), device)
                reply = [{'arm': chunk[None, :, :6], 'gripper': chunk[None, :, 6:7]},
                         {'latency_s': time.time() - t}]
            else:
                reply = {'error': f"unknown endpoint {request.get('endpoint')!r}"}
        except Exception as e:  # the client gets the error rather than a timeout
            reply = {'error': f"{type(e).__name__}: {e}"}
        socket.send(msgpack.packb(reply, default=msgpack_numpy.encode))


if __name__ == '__main__':
    main()
