"""Train the DISCOHouse operator network on the pure Euler and diffusion arms (no Navier-Stokes data).

Same architecture and configuration as the released NOS Navier-Stokes network. Training recipe: from 16 context
frames the network encodes an operator code, decodes it into the weights of a neural vector field, and rolls it
out K steps from a random frame of the same trajectory; relative L2 loss. K follows a curriculum from 1 to 16
over the first 60% of training. AdamW, linear warmup then cosine decay, gradient clipping at 1.

  python -m navier_stokes.train_network --train-h5 DATA/trajectories_gpu0.h5 --test-h5 DATA/ns_test.h5 \
      --out runs/r256_s0 --pool 1 --seed 0
"""
import argparse
import json
import math
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import _LRScheduler

from .nos import CFG, VSCALE, DISCOHouse, device
from src.utils.database import RelativeL2  # noqa: E402  (upstream)

CTX = 16


class WarmupCosine(_LRScheduler):
    def __init__(self, opt, warmup, total, min_ratio=1e-3, last=-1):
        self.w, self.t, self.mr = warmup, total, min_ratio
        super().__init__(opt, last)

    def get_lr(self):
        e = self.last_epoch
        if e <= self.w:
            s = e / self.w if self.w > 0 else 1.0
        else:
            q = min((e - self.w) / (self.t - self.w), 1.0)
            s = self.mr + 0.5 * (1 - self.mr) * (1 + math.cos(math.pi * q))
        return [b * s for b in self.base_lrs]


def pool(x, factor):
    sh = x.shape
    x = F.avg_pool2d(x.reshape(-1, 1, sh[-2], sh[-1]), factor)
    return x.reshape(*sh[:-2], sh[-2] // factor, sh[-1] // factor)


class Arms:
    """Training windows from the 'euler' and 'diffusion' arms of one shard."""

    def __init__(self, path, factor, max_trajs=None):
        f = h5py.File(path, "r")
        self.arms = [f[a] for a in ("euler", "diffusion") if a in f] or [f["trajectories"]]
        self.T = self.arms[0].shape[1]
        self.factor, self.max_trajs = factor, max_trajs

    def batch(self, bs, K, rng, dev):
        ctxs, u0s, tgts = [], [], []
        for _ in range(bs):
            arm = self.arms[rng.integers(0, len(self.arms))]
            n = min(arm.shape[0], self.max_trajs or arm.shape[0])
            i = int(rng.integers(0, n))
            t0 = int(rng.integers(0, self.T - CTX))
            ta = int(rng.integers(0, self.T - K - 1))

            def grab(t):
                x = arm[i, t]
                return x[0] if x.ndim == 3 else x
            ctxs.append(np.stack([grab(t) for t in range(t0, t0 + CTX)]))
            u0s.append(grab(ta))
            tgts.append(np.stack([grab(t) for t in range(ta + 1, ta + 1 + K)]))
        f = lambda x: pool(torch.from_numpy(np.stack(x)).float(), self.factor)  # noqa: E731
        return (f(ctxs).unsqueeze(2).to(dev) / VSCALE, f(u0s).unsqueeze(1).to(dev) / VSCALE,
                f(tgts).unsqueeze(2).to(dev) / VSCALE)


@torch.no_grad()
def per_step_error(m, test, factor, dev, H=16):
    sl = torch.tensor([0], device=dev)
    acc = np.zeros(H)
    for tr_np in test:
        tr = pool(torch.from_numpy(tr_np).float(), factor).unsqueeze(1).to(dev) / VSCALE
        tl, meta = m.encode_theta_latent(tr[:CTX].unsqueeze(0), sl)
        theta = m.decode_theta(tl, 2)
        u = tr[CTX - 1].unsqueeze(0)
        for t in range(H):
            pred, _ = m.solve_ode(u, theta, sl, 2, integration_time=m.default_integration_time, n_future_steps=1,
                                  metadata=meta)
            u = pred[:, 0] if pred.dim() == 5 else pred
            tg = tr[CTX + t].unsqueeze(0)
            acc[t] += (torch.linalg.norm(u.flatten() - tg.flatten()) / (torch.linalg.norm(tg.flatten()) + 1e-8)).item()
    return acc / len(test)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-h5", required=True)
    p.add_argument("--test-h5", required=True, help="Navier-Stokes test file, used only to report errors")
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=40000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--max-k", type=int, default=16)
    p.add_argument("--pool", type=int, default=2, help="average-pool factor on 256 x 256 fields (1 = full res)")
    p.add_argument("--eval-every", type=int, default=4000)
    p.add_argument("--eval-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    dev = device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    m = DISCOHouse(**CFG).to(dev).train()
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=a.lr, weight_decay=1e-6)
    ckpt, start = os.path.join(a.out, "ckpt.pt"), 0
    if a.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["it"]
    sched = WarmupCosine(opt, a.warmup, a.iters)
    for _ in range(start):
        sched.step()
    loss_fn = RelativeL2()
    data = Arms(a.train_h5, a.pool)
    test = np.asarray(h5py.File(a.test_h5, "r")["trajectories"][:a.eval_n], dtype=np.float32)
    test = test[:, :, 0] if test.ndim == 5 else test

    sl = torch.tensor([0], device=dev)
    losses, evals, t0 = [], [], time.time()
    for it in range(start, a.iters):
        K = max(1, min(a.max_k, 1 + int(a.max_k * (it / a.iters) / 0.6)))
        m.max_steps = 4
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(a.grad_accum):
            ctx, u0, tgt = data.batch(a.batch_size, K, rng, dev)
            tl, meta = m.encode_theta_latent(ctx, sl)
            theta = m.decode_theta(tl, 2)
            if isinstance(meta, dict):
                meta = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in meta.items()}
            yp, _ = m.solve_ode(u0, theta, sl, 2, integration_time=m.default_integration_time, n_future_steps=K,
                                metadata=meta)
            loss = loss_fn(yp, tgt[:, :yp.shape[1]] if yp.dim() == 5 else tgt) / a.grad_accum
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad], 1.0)
        opt.step(); sched.step(); losses.append(step_loss)
        if dev.type == "cuda" and (it + 1) % 200 == 0:
            torch.cuda.empty_cache()
        if (it + 1) % 500 == 0:
            print(f"it {it + 1}: loss {np.mean(losses[-500:]):.5f} K={K} {time.time() - t0:.0f}s", flush=True)
        if (it + 1) % a.eval_every == 0 or it == a.iters - 1:
            m.eval(); err = per_step_error(m, test, a.pool, dev); m.train()
            evals.append({"it": it + 1, "per_step_mean": float(err.mean()), "final": float(err[-1]),
                          "curve": err.tolist()})
            print(f"  eval it {it + 1}: Navier-Stokes per-step error {err.mean():.4f}, last {err[-1]:.4f}", flush=True)
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "it": it + 1}, ckpt)
            json.dump({"cfg": CFG, "args": vars(a), "evals": evals}, open(os.path.join(a.out, "train.json"), "w"),
                      indent=2)


if __name__ == "__main__":
    main()
