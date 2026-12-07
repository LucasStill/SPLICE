"""SPLICE operator library on top of a frozen DISCOHouse network.

A library is a set of operator codes ("atoms", one THETA_DIM vector each). The frozen network decodes a code
into the weights of a neural vector field f_k. A window of a trajectory is explained as an additive mixture
du/dt = sum_k w_k f_k(u) with non-negative weights w found by NNLS (the w-step). Discovery then updates the
codes so that rolling the mixture forward matches the data (the theta-step).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import nnls
from torch.func import functional_call, vmap

from .nos import THETA_DIM, vectors_to_parameters


def standardize(x, dims, eps=1e-6):
    mean = x.mean(dim=dims, keepdim=True)
    std = x.std(dim=dims, keepdim=True) + eps
    return (x - mean) / std, mean, std


def downsample(x, res):
    """Average-pool the last two (square) dimensions to res x res."""
    t = torch.as_tensor(x).float()
    sh = t.shape
    if sh[-1] == res:
        return t
    return F.avg_pool2d(t.reshape(-1, 1, sh[-2], sh[-1]), sh[-1] // res).reshape(*sh[:-2], res, res)


def vector_field(net, theta, u, dim=2):
    """f_theta(u) of the network's operator net. theta (B, P) decoded weights, u (B, C, H, W)."""
    x = u.unsqueeze(1)
    sl = torch.zeros(u.shape[0], 1, dtype=torch.long, device=u.device)
    params = vectors_to_parameters(theta, dict(net.opnns[str(dim)].named_parameters()))
    out = vmap(functional_call, in_dims=(None, 0, 0))(net.opnns[str(dim)], params, (x, sl))
    return out.squeeze(1)


class Library(nn.Module):
    """n_atoms trainable codes on a frozen network."""

    def __init__(self, net, n_atoms, ldim=THETA_DIM):
        super().__init__()
        self.net = net
        self.n_atoms = n_atoms
        self.atoms = nn.Parameter(0.3 * torch.randn(n_atoms, ldim))

    def thetas(self):
        return self.net.decode_theta(self.atoms, 2)          # (M, P)

    def step(self, u, thetas, w):
        """One model step of the weighted mixture: two RK4 substeps of size 1/2 in standardized space."""
        B = u.shape[0]

        def mix(z):
            out = torch.zeros_like(z)
            for m in range(self.n_atoms):
                th = thetas[m].unsqueeze(0).expand(B, -1)
                out = out + w[:, m].view(B, 1, 1, 1) * vector_field(self.net, th, z)
            return out

        z, mean, std = standardize(u, dims=(1, 2, 3))
        h = 0.5
        for _ in range(2):
            k1 = mix(z)
            k2 = mix(z + 0.5 * h * k1)
            k3 = mix(z + 0.5 * h * k2)
            k4 = mix(z + h * k3)
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z * std + mean


def nnls_weights(lib, windows, n_sub=1024, l1=1e-3, rng=None):
    """w-step. windows (B, L, 1, H, W). For each window, non-negative weights w (M,) such that the finite
    difference of the standardized window is best explained by sum_m w_m f_m, on n_sub random pixels, with a
    small L1 penalty. Returns (weights (B, M) tensor, residual norms (B,) array)."""
    B, L, C, H, W = windows.shape
    M = lib.n_atoms
    thetas = lib.thetas().detach()
    weights = np.zeros((B, M))
    res = np.zeros(B)
    idx = (rng or np.random).integers(0, H * W, n_sub)
    for b in range(B):
        z, _, _ = standardize(windows[b:b + 1], dims=(1, 3, 4))
        zf = z[0, :-1]
        dz = (z[0, 1:] - z[0, :-1]).reshape(L - 1, -1)[:, idx].reshape(-1).cpu().numpy()
        cols = []
        for m in range(M):
            th = thetas[m].unsqueeze(0).expand(zf.shape[0], -1)
            cols.append(vector_field(lib.net, th, zf).reshape(L - 1, -1)[:, idx].reshape(-1).cpu().numpy())
        A = np.vstack([np.stack(cols, 1), math.sqrt(l1) * np.ones((1, M))])
        weights[b], res[b] = nnls(A, np.concatenate([dz, np.zeros(1)]))
    return torch.from_numpy(weights).float().to(lib.atoms.device), res


def save_library(path, atoms, **meta):
    torch.save({"atoms": torch.as_tensor(atoms).detach().cpu().float(), "n_atoms": int(len(atoms)), **meta}, path)


def load_atoms(path, dev="cpu"):
    st = torch.load(path, map_location=dev, weights_only=False)
    return (st["atoms"] if isinstance(st, dict) else st).float()
