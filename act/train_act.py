#!/usr/bin/env python3
"""Train the ACT baseline on a RAPID GR00T training set (see act_common.py for what it matches).

    python act/train_act.py --data ~/groot_data/<set> [--holdout ~/groot_data/<set>_holdout ...] \
        --out ~/act_runs/<name> [--steps 60000] [--batch 16] [--save-every 10000] [--resume]

Runs in the ACT venv (act/setup_act.sh), on the Thor, with the robot idle. Every checkpoint
(<out>/checkpoint-<step>: the policy, stats.json, and optimizer.pt to resume) is scored open loop,
GR00T's way (every 16 steps predict 16; MAE of arm and gripper) against "hold still", on each
holdout and on the first 5 training episodes: <out>/evaluation.txt.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torchvision.transforms import v2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_common as ac  # noqa: E402


def latest_checkpoint(out):
    steps = [int(d.split('-')[1]) for d in os.listdir(out) if d.startswith('checkpoint-')
             and os.path.exists(os.path.join(out, d, 'optimizer.pt'))] if os.path.isdir(out) else []
    return max(steps) if steps else None


def evaluate(policy, stats, sets, out, step, device):
    lines = []
    for name, episodes in sets:
        scores = [ac.open_loop_mae(policy, stats, e, device) for e in episodes]
        mae, still = np.mean([s[0] for s in scores]), np.mean([s[1] for s in scores])
        lines.append(f"checkpoint {step}: {name}: MAE {mae:.4f} (hold still {still:.4f}) over {len(scores)} episodes")
    with open(os.path.join(out, 'evaluation.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    policy.train()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--holdout', nargs='*', default=None, help='default: <data>_holdout if it exists')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=60000)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--save-every', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', action='store_true', help='continue from the latest checkpoint in --out')
    args = p.parse_args()
    device = 'cuda'
    out = os.path.expanduser(args.out)
    data = os.path.expanduser(args.data)
    holdouts = args.holdout if args.holdout is not None else \
        ([data + '_holdout'] if os.path.isdir(data + '_holdout') else [])
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)

    t0 = time.time()
    episodes, _ = ac.load_set(data)
    eval_sets = [(os.path.basename(h.rstrip('/')), ac.load_set(os.path.expanduser(h))[0]) for h in holdouts]
    eval_sets.append(('train (first 5)', episodes[:5]))
    state_dim = episodes[0][0].shape[1]
    stats = ac.compute_stats(episodes)
    index = [(e, t) for e, (s, _, _) in enumerate(episodes) for t in range(len(s))]
    print(f"{len(episodes)} episodes, {len(index)} frames, state {state_dim}, loaded in {time.time() - t0:.0f} s; "
          f"eval: {[n for n, _ in eval_sets]}", flush=True)
    # Frames stay uint8 on the GPU (~2.5 GB for 100 episodes at 240x320); jitter and normalize per batch.
    frames = [torch.from_numpy(f).to(device) for _, _, f in episodes]
    mean = torch.tensor(ac.IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(ac.IMAGENET_STD, device=device).view(3, 1, 1)
    # GR00T's colour jitter for these sets (finetune.sh JITTER): brightness/contrast/saturation 0.1, hue 0.02.
    jitter = v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)

    policy = ac.make_policy(state_dim, device).to(device)
    backbone = [q for n, q in policy.named_parameters() if n.startswith('model.backbone') and q.requires_grad]
    rest = [q for n, q in policy.named_parameters() if not n.startswith('model.backbone') and q.requires_grad]
    optimizer = torch.optim.AdamW([{'params': rest}, {'params': backbone}], lr=args.lr, weight_decay=1e-4)
    start = 0
    if args.resume and latest_checkpoint(out):
        start = latest_checkpoint(out)
        ckpt = os.path.join(out, f'checkpoint-{start}')
        policy.load_state_dict(torch.load(os.path.join(ckpt, 'policy.pt'), map_location=device))
        state = torch.load(os.path.join(ckpt, 'optimizer.pt'), map_location=device)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'].cpu())   # map_location moved it; the CPU generator's state
        np.random.seed(args.seed + start)   # the batch sampler: a fresh draw, not step 1's again
        stats = ac.load_stats(os.path.join(ckpt, 'stats.json'))
        print(f"resumed from {ckpt}", flush=True)
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump({**vars(args), 'state_dim': state_dim, 'image_hw': ac.IMAGE_HW, 'chunk': ac.CHUNK,
                   'episodes': len(episodes), 'frames': len(index), 'holdouts': holdouts,
                   'parameters': sum(q.numel() for q in policy.parameters())}, f, indent=1)
    print(f"ACT: {sum(q.numel() for q in policy.parameters()) / 1e6:.1f}M parameters", flush=True)

    policy.train()
    t_log, losses = time.time(), []
    for step in range(start + 1, args.steps + 1):
        picks = [index[i] for i in np.random.randint(len(index), size=args.batch)]
        chunks, pads = zip(*(ac.relative_chunk(episodes[e][0], episodes[e][1], t) for e, t in picks))
        states = np.stack([episodes[e][0][t] for e, t in picks])
        images = torch.stack([jitter(frames[e][t].permute(2, 0, 1).float() / 255.0) for e, t in picks])
        batch = {
            'observation.state': torch.from_numpy((states - stats['state_mean']) / stats['state_std']).float().to(device),
            ac.IMAGE_KEY: (images.clamp(0, 1) - mean) / std,
            'action': torch.from_numpy((np.stack(chunks) - stats['action_mean']) / stats['action_std']).float().to(device),
            'action_is_pad': torch.from_numpy(np.stack(pads)).to(device),
        }
        loss, parts = policy.forward(batch)   # fp32: a ~50M model needs no mixed precision
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        losses.append(parts)
        if step % 100 == 0:
            l1 = np.mean([x['l1_loss'] for x in losses]); kld = np.mean([x.get('kld_loss', 0) for x in losses])
            print(f"step {step}: l1 {l1:.4f} kld {kld:.4f}, {(time.time() - t_log) / 100:.3f} s/step", flush=True)
            t_log, losses = time.time(), []
        if step % args.save_every == 0 or step == args.steps:
            ckpt = os.path.join(out, f'checkpoint-{step}')
            os.makedirs(ckpt, exist_ok=True)
            torch.save(policy.state_dict(), os.path.join(ckpt, 'policy.pt'))
            ac.save_stats(stats, os.path.join(ckpt, 'stats.json'))
            with open(os.path.join(ckpt, 'run.json'), 'w') as f:
                json.dump({'state_dim': state_dim, 'step': step}, f)
            torch.save({'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state()},
                       os.path.join(ckpt, 'optimizer.pt'))
            previous = [d for d in os.listdir(out) if d.startswith('checkpoint-') and d != f'checkpoint-{step}']
            for d in previous:   # keep the optimizer state of the latest only (resume needs one)
                path = os.path.join(out, d, 'optimizer.pt')
                if os.path.exists(path):
                    os.remove(path)
            evaluate(policy, stats, eval_sets, out, step, device)
    print(f"done in {(time.time() - t0) / 3600:.1f} h: {out}", flush=True)


if __name__ == '__main__':
    main()
