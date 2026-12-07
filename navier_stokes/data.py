"""Navier-Stokes data (Hugging Face dataset sogeeking/disco-ns).

The training split comes as 8 shards ns_train_gpu{0..7}.h5 (also accepted under the upstream name
trajectories_gpu{0..7}.h5). Each shard holds three arms: 'euler' and
'diffusion' (the pure mechanisms, used to train the network) and 'navier_stokes' (coupled flows, 16
viscosities). Fields are 256 x 256 vorticity snapshots.
"""
import json
import os

import h5py
import numpy as np
import torch

from .library import downsample
from .nos import VSCALE

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_COUPLED_POOL = os.path.join(HERE, "libraries", "coupled_discovery_pool.json")


def layout(data_dir, n_shards=8):
    """Folder whose shards are named trajectories_gpu{i}.h5 (the upstream loader's naming). The Hugging Face
    download names them ns_train_gpu{i}.h5; in that case a sibling folder of symlinks is created once."""
    if os.path.exists(os.path.join(data_dir, "trajectories_gpu0.h5")):
        return data_dir
    if not os.path.exists(os.path.join(data_dir, "ns_train_gpu0.h5")):
        raise FileNotFoundError(f"no trajectories_gpu0.h5 or ns_train_gpu0.h5 in {data_dir}")
    linked = os.path.join(data_dir, "_trajectories")
    os.makedirs(linked, exist_ok=True)
    for i in range(n_shards):
        dst = os.path.join(linked, f"trajectories_gpu{i}.h5")
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(data_dir, f"ns_train_gpu{i}.h5")), dst)
    return linked


def shard(data_dir, i):
    return os.path.join(layout(data_dir), f"trajectories_gpu{i}.h5")


def _frames(arr, i, t0, length):
    fr = arr[i, t0:t0 + length]
    return fr[:, 0] if fr.ndim == 4 else fr


def to_model(frames, res, dev):
    """(B, L, H, W) numpy -> (B, L, 1, res, res) tensor scaled for the network."""
    return downsample(torch.from_numpy(np.stack(frames)).float(), res).unsqueeze(2).to(dev) / VSCALE


class PureMixtures:
    """Windows drawn from the pure 'euler' and 'diffusion' arms of one shard (no labels are returned)."""

    def __init__(self, data_dir, res, dev, shard_idx=0):
        f = h5py.File(shard(data_dir, shard_idx), "r")
        self.arms = [f["euler"], f["diffusion"]]
        self.T = self.arms[0].shape[1]
        self.res, self.dev = res, dev

    def windows(self, n, length, rng):
        out = []
        for _ in range(n):
            arm = self.arms[rng.integers(0, len(self.arms))]
            i = int(rng.integers(0, arm.shape[0]))
            t0 = int(rng.integers(0, self.T - length))
            out.append(_frames(arm, i, t0, length))
        return to_model(out, self.res, self.dev)


class CoupledFlows:
    """Windows drawn from coupled 'navier_stokes' trajectories, restricted to a pool of (shard, row) entries
    that is disjoint from every trajectory the Table 3 scorer and its validation split read
    (libraries/coupled_discovery_pool.json)."""

    def __init__(self, data_dir, res, dev, pool_file=DEFAULT_COUPLED_POOL):
        pool = json.load(open(pool_file))
        self.entries = np.array(pool["entries"], dtype=np.int64)
        self.arms = [h5py.File(shard(data_dir, i), "r")["navier_stokes"] for i in range(pool["n_shards"])]
        self.T = self.arms[0].shape[1]
        self.res, self.dev = res, dev

    def windows(self, n, length, rng):
        out = []
        for _ in range(n):
            s, row = self.entries[rng.integers(0, len(self.entries))]
            t0 = int(rng.integers(0, self.T - length))
            out.append(_frames(self.arms[int(s)], int(row), t0, length))
        return to_model(out, self.res, self.dev)


def warm_start_contexts(data_dir, n_atoms, res, dev, shard_idx=0, ctx=16):
    """Context windows used to initialise a library with half Euler and half diffusion encodings: Euler
    trajectories 0, 20, 40, ... and one diffusion trajectory per viscosity, spread over the 16 viscosities
    (the diffusion arm is stored viscosity by viscosity)."""
    f = h5py.File(shard(data_dir, shard_idx), "r")
    n_visc = len(f.attrs["viscosities"]) if "viscosities" in f.attrs else 16
    need = n_atoms // 2 + 1
    out = []
    for arm in ("euler", "diffusion"):
        if arm == "diffusion":
            per = f[arm].shape[0] // n_visc
            idx = [round(v * (n_visc - 1) / max(1, need - 1)) * per for v in range(need)]
        else:
            idx = [v * 20 for v in range(need)]
        for i in idx:
            raw = f[arm][i, :ctx]
            raw = raw[:, 0] if raw.ndim == 4 else raw
            out.append(downsample(torch.from_numpy(raw).float(), res).unsqueeze(1).unsqueeze(0).to(dev) / VSCALE)
    return out[:n_atoms]
