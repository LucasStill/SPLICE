"""Spectral data generation for 1D advection diffusion (Serrano et al. 2026, Appendix A.1)."""
from __future__ import annotations

import numpy as np

L_DOMAIN = 16.0
NX = 256
NT = 100
T_FINAL = 10.0
DT = T_FINAL / NT

def fractal_ic(rng: np.random.Generator, nx: int = NX, degree: int = 256,
               power: float | None = None) -> np.ndarray:
    """u0(x) = sum_k a_k k^{-power} sin(k theta + phi_k), normalized to"""
    if power is None:
        power = rng.uniform(1.0, 4.0)
    theta = 2.0 * np.pi * np.arange(nx) / nx
    k = np.arange(1, degree + 1)
    a = rng.standard_normal(degree)
    phi = rng.uniform(0, 2 * np.pi, degree)
    u0 = (a[:, None] * (k[:, None] ** -power) *
          np.sin(k[:, None] * theta[None, :] + phi[:, None])).sum(0)
    u0 = u0 - u0.mean()
    u0 = u0 / (u0.std() + 1e-12)
    return u0.astype(np.float64)

def evolve(u0: np.ndarray, v: float, D: float, nt: int = NT,
           dt: float = DT, length: float = L_DOMAIN) -> np.ndarray:
    """Exact spectral evolution. Returns (nt, nx) with t = 0, dt, ..., (nt 1)dt."""
    nx = u0.shape[-1]
    u0_hat = np.fft.rfft(u0)
    kphys = 2.0 * np.pi * np.fft.rfftfreq(nx, d=length / nx)
    t = np.arange(nt) * dt
    decay = np.exp(-D * kphys[None, :] ** 2 * t[:, None])
    phase = np.exp(-1j * kphys[None, :] * v * t[:, None])
    traj = np.fft.irfft(u0_hat[None, :] * decay * phase, n=nx, axis=-1)
    return traj.astype(np.float32)

def make_split(n_configs: int, n_traj: int = 2, seed: int = 0,
               mode: str = "train", ic_power: float | None = None,
               nt: int = NT) -> tuple[np.ndarray, np.ndarray]:
    """Generate a dataset."""
    rng = np.random.default_rng(seed)
    data = np.empty((n_configs, n_traj, nt, NX), dtype=np.float32)
    coeffs = np.empty((n_configs, 2), dtype=np.float32)
    for i in range(n_configs):
        if mode == "train":
            if i % 2 == 0:
                v, D = rng.uniform(0.01, 1.0), 0.0
            else:
                v, D = 0.0, rng.uniform(0.001, 1.0)
        elif mode == "composition":
            v, D = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)
        elif mode == "extrap_adv":
            v, D = rng.uniform(1.0, 3.0), 0.0
        elif mode == "extrap_diff":
            v, D = 0.0, rng.uniform(1.0, 3.0)
        else:
            raise ValueError(mode)
        coeffs[i] = (v, D)
        for j in range(n_traj):
            u0 = fractal_ic(rng, power=ic_power)
            data[i, j] = evolve(u0, v, D, nt=nt)
    return data, coeffs

if __name__ == "__main__":
    import argparse, os
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/data")
    p.add_argument("--n-train", type=int, default=2048)
    p.add_argument("--n-test", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data, coeffs = make_split(args.n_train, n_traj=2, seed=args.seed, mode="train")
    np.savez_compressed(f"{args.out}/train.npz", data=data, coeffs=coeffs)
    print("train:", data.shape)

    for mode in ["composition", "extrap_adv", "extrap_diff"]:
        d, c = make_split(args.n_test, n_traj=1, seed=args.seed + 1,
                          mode=mode, ic_power=3.0)
        np.savez_compressed(f"{args.out}/{mode}.npz", data=d, coeffs=c)
        print(mode, d.shape)
