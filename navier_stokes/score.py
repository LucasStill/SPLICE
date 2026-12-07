"""Score an operator library on coupled Navier-Stokes (Table 3).

For each of the 12 held-out viscosities, 20% of the trajectories form a validation split (seeded, unused here)
and the first 8 of the remaining 80% are scored. For each trajectory the library is composed zero-shot: the
upstream beam search picks up to 3 codes from the library on the 16 observed frames, then the composition is
rolled out with Strang splitting for 16 frames. The reported number is the relative L2 error over those 16
frames, averaged over trajectories, then over viscosities.

  python -m navier_stokes.score --network r256_s0.pt --library navier_stokes/libraries/coupled_flows/coupled_s0.pt \
      --data-dir DATA --out score.json
  python -m navier_stokes.score --released NOS/last.ckpt --data-dir DATA --out nos.json     # released codebook
  python -m navier_stokes.score --persistence --data-dir DATA --out persistence.json
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch

from .data import layout
from .library import downsample, load_atoms
from .nos import VSCALE, device, load_network, load_released
from test_time_compute.ttc_methods import beam_search_operator_selection_batch  # noqa: E402  (upstream, via nos)
from test_time_compute.ttc_utils import get_relative_l2_error  # noqa: E402
from src.utils.euler_ns_dataset import NavierStokesDataset  # noqa: E402

EVAL_VISCOSITIES = [2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
N_IN, HORIZON, DT = 16, 16, 0.08
VAL_SEED, VAL_FRAC = 20291029, 0.20


def split(n, visc):
    """(validation indices, reported indices) into the trajectories of one viscosity."""
    perm = np.random.RandomState(VAL_SEED + visc).permutation(n)
    nval = max(2, int(round(VAL_FRAC * n)))
    return perm[:nval], perm[nval:]


class Trajectories:
    def __init__(self, data_dir, dev, res=256, num_gpus=8, n_ns_ics=512):
        self.res = res
        self.ds = NavierStokesDataset(file_dir=layout(data_dir, num_gpus), num_gpus=num_gpus, N_ns_ics=n_ns_ics)
        self.groups = {}
        for g, (_f, _l, v) in enumerate(self.ds.indices):
            self.groups.setdefault(int(v), []).append(g)
        self.files, self.dev = {}, dev

    def io(self, g):
        fp, row, _ = self.ds.indices[g]
        if fp not in self.files:
            self.files[fp] = h5py.File(fp, "r")
        key = "navier_stokes" if "navier_stokes" in self.files[fp] else "trajectories"
        tr = np.asarray(self.files[fp][key][row], dtype=np.float32)
        tr = tr[:, 0] if tr.ndim == 4 else tr
        tr = downsample(tr, self.res).to(self.dev) / VSCALE
        return tr[:N_IN][None, :, None], tr[N_IN:N_IN + HORIZON][None, :, None]

    def reported(self, visc, n_rep):
        idx = np.array(self.groups[visc])
        return idx[split(len(idx), visc)[1]][:n_rep].tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--library", help="library .pt ({'atoms': (K, 4)}); needs --network")
    src.add_argument("--released", help="released NOS checkpoint: its network and per-viscosity codebook")
    src.add_argument("--persistence", action="store_true", help="copy the last observed frame")
    p.add_argument("--network", help="our network checkpoint (with --library)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-rep", type=int, default=8)
    p.add_argument("--viscosities", type=int, nargs="+", default=EVAL_VISCOSITIES)
    p.add_argument("--batch", type=int, default=16, help="beam search batch size")
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--n-ns-ics", type=int, default=512, help="trajectories per viscosity in the dataset")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    dev = device(a.device)
    rel = get_relative_l2_error()
    data = Trajectories(a.data_dir, dev, res=a.res, n_ns_ics=a.n_ns_ics)

    if a.library:
        assert a.network, "--library needs --network"
        net, ops = load_network(a.network, dev), load_atoms(a.library, dev)
    elif a.released:
        net, ops = load_released(a.released, dev)

    out = {"source": a.library or a.released or "persistence", "per_viscosity": {}}
    for v in a.viscosities:
        errs = []
        for g in data.reported(v, a.n_rep):
            inp, tgt = data.io(g)
            if a.persistence:
                pred = inp[:, N_IN - 1:N_IN].expand_as(tgt)
            else:
                _, _, pred = beam_search_operator_selection_batch(
                    net, ops, inp, tgt, beam_width=4, max_operators=3, min_improvement_threshold=1.0, dt=DT,
                    batch_size=a.batch, splitting_method="strang", refinement_factor=4)
            errs.append(rel(pred, tgt).item())
        out["per_viscosity"][str(v)] = {"nu": float(data.ds.get_viscosity(v)), "mean": float(np.nanmean(errs)),
                                        "n": len(errs)}
        print(f"viscosity {v}: {out['per_viscosity'][str(v)]['mean']:.5f} (n={len(errs)})", flush=True)
    out["mean"] = float(np.mean([x["mean"] for x in out["per_viscosity"].values()]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"mean over {len(a.viscosities)} viscosities: {out['mean']:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
