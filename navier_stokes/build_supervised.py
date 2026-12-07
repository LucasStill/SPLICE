"""Supervised library (Table 3, row "Supervised"): codes encoded by label from pure training trajectories.

One Euler code (mean of the encodings of Euler trajectories 0..3) and one diffusion code per training viscosity:
the diffusion arm is stored viscosity by viscosity, so trajectory v * n_per_viscosity is the first trajectory of
viscosity v. Each code is the network's encoding of the first 10 frames. With --n-diff 16 (paper) every
viscosity gets a code, 17 codes in total.

  python -m navier_stokes.build_supervised --network runs/r256_s0/ckpt.pt \
      --train-h5 data/disco-ns/ns_train_gpu0.h5 --out libraries/supervised_s0.pt
"""
import argparse

import h5py
import torch

from .library import downsample, save_library
from .nos import VSCALE, device, load_network

CONTEXT = 10


@torch.no_grad()
def encode(net, frames, res, dev):
    x = downsample(frames[:CONTEXT], res)[None, :, None].to(dev) / VSCALE
    return net.encode_theta_latent(x, torch.tensor([0], device=dev))[0][0].cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", required=True)
    p.add_argument("--train-h5", required=True, help="a training shard with 'euler' and 'diffusion' arms")
    p.add_argument("--out", required=True)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--n-diff", type=int, default=16, help="diffusion codes, spread over the viscosities")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    dev = device(a.device)
    net = load_network(a.network, dev)
    f = h5py.File(a.train_h5, "r")

    def frames(arm, i):
        x = f[arm][i, :CONTEXT]
        return torch.from_numpy(x[:, 0] if x.ndim == 4 else x).float()

    codes = [torch.stack([encode(net, frames("euler", i), a.res, dev) for i in range(4)]).mean(0)]
    n_visc = len(f.attrs["viscosities"]) if "viscosities" in f.attrs else 16
    per = f["diffusion"].shape[0] // n_visc
    viscosities = [round(v * (n_visc - 1) / max(1, a.n_diff - 1)) for v in range(a.n_diff)]
    codes += [encode(net, frames("diffusion", v * per), a.res, dev) for v in viscosities]
    save_library(a.out, torch.stack(codes), network=a.network, euler_codes=1, diffusion_viscosities=viscosities)
    print(f"{len(codes)} codes (1 Euler + diffusion at viscosity indices {viscosities}) -> {a.out}")


if __name__ == "__main__":
    main()
