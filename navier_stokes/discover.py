"""Label-free discovery of an operator library on Navier-Stokes data (SPLICE, Table 3).

Starting from a library warm-started with encodings of a few pure Euler and diffusion trajectories, each round
  1. draws a batch of unlabeled windows,
  2. w-step: fits non-negative mixture weights per window (NNLS on du/dt),
  3. optionally reseeds dead codes (max weight < 0.05) from the encodings of the worst-explained windows,
     keeping the candidate with the lowest residual on fresh windows,
  4. theta-step: updates the codes so that rolling the weighted mixture 1 and 2 steps matches the windows.
The library of every round is saved. With --select heldout, the returned library is the round with the lowest
NNLS residual on a fixed set of held-out windows (label-free). Each round's codes are identified against
exact Euler and diffusion solvers (identify.py), for reporting only.

Paper settings
  coupled flows : --arm coupled --reseed --select heldout --res 256   (network r256_s{seed % 3})
  pure mixtures : --arm pure    --select last           --res 128
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import data as D
from .identify import identify, null_thresholds, probes
from .library import Library, nnls_weights, save_library
from .nos import THETA_DIM, device, load_network


def nrmse(a, b):
    return ((a - b).pow(2).sum(-1).sqrt() / (b.pow(2).sum(-1).sqrt() + 1e-12)).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", required=True, help="trained network checkpoint (train_network.py)")
    p.add_argument("--data-dir", required=True, help="folder with ns_train_gpu{0..7}.h5 (or trajectories_gpu{0..7}.h5)")
    p.add_argument("--arm", choices=["coupled", "pure"], required=True)
    p.add_argument("--pool", default=D.DEFAULT_COUPLED_POOL, help="coupled arm: (shard, row) pool file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--n-atoms", type=int, default=6)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--theta-iters", type=int, default=40)
    p.add_argument("--batch", type=int, default=6, help="windows per round")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2])
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--reseed", action="store_true", help="reseed dead codes (all but the last 3 rounds)")
    p.add_argument("--select", choices=["heldout", "last"], default="heldout")
    p.add_argument("--n-heldout", type=int, default=24)
    p.add_argument("--heldout-seed", type=int, default=777)
    p.add_argument("--no-identify", action="store_true", help="skip the per-round identification")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = device(a.device)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = load_network(a.network, dev)
    for q in net.parameters():
        q.requires_grad_(False)
    lib = Library(net, a.n_atoms, THETA_DIM).to(dev)
    opt = torch.optim.AdamW([lib.atoms], lr=a.lr)

    sl = torch.tensor([[0]], device=dev)
    with torch.no_grad():
        lib.atoms.data = torch.stack([net.encode_theta_latent(c, sl)[0][0]
                                      for c in D.warm_start_contexts(a.data_dir, a.n_atoms, a.res, dev)]).clone()

    source = (D.CoupledFlows(a.data_dir, a.res, dev, a.pool) if a.arm == "coupled"
              else D.PureMixtures(a.data_dir, a.res, dev))
    heldout = source.windows(a.n_heldout, a.window, np.random.default_rng(a.heldout_seed))
    probes_np = probes(a.seed, a.res)
    thr = None if a.no_identify else null_thresholds(net, a.n_atoms, THETA_DIM, probes_np, dev)

    trace = []
    for r in range(a.rounds):
        t0 = time.time()
        win = source.windows(a.batch, a.window, rng)
        w, res = nnls_weights(lib, win, rng=rng)
        if a.reseed and r < a.rounds - 3:
            dead = [j for j in range(a.n_atoms) if float(w.max(0).values[j]) < 0.05]
            if dead:
                order = np.argsort(np.asarray(res))[::-1]
                with torch.no_grad():
                    fresh = source.windows(a.batch, a.window, rng)
                    for k, j in enumerate(dead):
                        best, best_res = None, np.inf
                        for c in range(3):
                            b = int(order[min(k * 3 + c, len(order) - 1)])
                            lib.atoms.data[j] = net.encode_theta_latent(win[b:b + 1], sl)[0][0]
                            r_c = float(np.mean(nnls_weights(lib, fresh, rng=rng)[1]))
                            if r_c < best_res:
                                best_res, best = r_c, lib.atoms.data[j].clone()
                        lib.atoms.data[j] = best
        u0 = win[:, 0]
        for _ in range(a.theta_iters):
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for h in a.horizons:            # one backward per horizon: same gradient, half the peak memory
                if h >= a.window:
                    continue
                thetas, u = lib.thetas(), u0
                for _ in range(h):
                    u = lib.step(u, thetas, w)
                l = nrmse(u.flatten(1), win[:, h].flatten(1)) / len(a.horizons)
                l.backward()
                loss += float(l)
            torch.nn.utils.clip_grad_norm_([lib.atoms], 1.0)
            opt.step()
        path = os.path.join(a.out_dir, f"library_r{r}.pt")
        save_library(path, lib.atoms, round=r, seed=a.seed, arm=a.arm, network=os.path.basename(a.network))
        with torch.no_grad():
            ho = float(np.mean(nnls_weights(lib, heldout, rng=np.random.default_rng(a.heldout_seed))[1]))
        rec = None if thr is None else identify(net, lib.atoms, probes_np, thr, dev)[0]
        trace.append({"round": r, "loss": round(loss, 5), "heldout_residual": round(ho, 5), "identified": rec,
                      "path": path, "sec": round(time.time() - t0, 1)})
        print(json.dumps(trace[-1]), flush=True)

    sel = min(trace, key=lambda t: t["heldout_residual"]) if a.select == "heldout" else trace[-1]
    final = os.path.join(a.out_dir, f"library_s{a.seed}.pt")
    save_library(final, torch.load(sel["path"], weights_only=False)["atoms"], round=sel["round"], seed=a.seed,
                 arm=a.arm, network=os.path.basename(a.network))
    json.dump({"args": vars(a), "rounds": trace, "selected_round": sel["round"], "library": final},
              open(os.path.join(a.out_dir, f"discover_s{a.seed}.json"), "w"), indent=2)
    print(f"selected round {sel['round']} -> {final}", flush=True)


if __name__ == "__main__":
    main()
