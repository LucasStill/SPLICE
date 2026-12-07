"""A tiny fake disco-ns dataset with the real layout (8 shards trajectories_gpu{i}.h5; arms euler, diffusion,
navier_stokes; attributes viscosities, n_snapshots, save_res, ns_start, ns_count) for CPU tests."""
import json
import os

import h5py
import numpy as np


def make(root, res=64, T=40, n_visc=16, per_visc=4, n_pure=64, n_shards=8, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    n_ns = n_visc * per_visc
    per_shard = n_ns // n_shards
    x = np.linspace(0, 2 * np.pi, res, endpoint=False)
    X, Y = np.meshgrid(x, x)

    def traj(n):
        a = rng.normal(size=(n, 1, 1, 1))
        t = np.linspace(0, 1, T)[None, :, None, None]
        return (a * np.sin(X + t) * np.cos(Y - t)).astype(np.float32)
    for i in range(n_shards):
        with h5py.File(os.path.join(root, f"trajectories_gpu{i}.h5"), "w") as f:
            f.attrs["viscosities"] = np.logspace(-4, -2, n_visc)
            f.attrs["n_snapshots"] = T
            f.attrs["save_res"] = res
            f.attrs["ns_start"] = i * per_shard
            f.attrs["ns_count"] = per_shard
            f["euler"] = traj(n_pure)
            f["diffusion"] = traj(n_visc * 2)
            f["navier_stokes"] = traj(per_shard)
            f["trajectories"] = traj(4)
    pool = {"n_shards": n_shards, "entries": [[i, r] for i in range(n_shards) for r in range(per_shard)]}
    json.dump(pool, open(os.path.join(root, "pool.json"), "w"))
    return per_visc
