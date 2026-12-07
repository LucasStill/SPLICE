"""Exact pseudo-spectral 2D vorticity solver used as the reference in operator identification.

Periodic domain [0, 2pi)^2. euler: d_t w + u . grad w = 0; diffusion: d_t w = nu * Lap w;
navier-stokes: both. Advection in physical space with 2/3 dealiasing, RK4 with CFL-adaptive dt,
viscosity exact via an integrating factor.
"""
from __future__ import annotations

import numpy as np
import torch

T_FINAL = 4.0
N_SNAP = 50
CFL = 0.4


def _wavenumbers(n: int, device):
    k = torch.fft.fftfreq(n, d=1.0 / n, device=device)  # integer wavenumbers (L=2pi)
    kx = k.view(-1, 1).expand(n, n)
    ky = k.view(1, -1).expand(n, n)
    k2 = kx ** 2 + ky ** 2
    k2_inv = torch.where(k2 > 0, 1.0 / k2, torch.zeros_like(k2))
    dealias = ((kx.abs() < n // 3) & (ky.abs() < n // 3)).to(torch.float64)
    return kx.to(torch.float64), ky.to(torch.float64), k2.to(torch.float64), k2_inv.to(torch.float64), dealias


def euler_ic(rng: np.random.Generator, n: int, n_modes: int = 5) -> np.ndarray:
    """w0(x,y) = sum a_nm sin(n x + phi) sin(m y + psi), var(a) ~ 10/(n+m)."""
    x = 2 * np.pi * np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    w = np.zeros((n, n))
    for nn in range(1, n_modes + 1):
        for mm in range(1, n_modes + 1):
            a = rng.standard_normal() * np.sqrt(10.0 / (nn + mm))
            phi, psi = rng.uniform(0, 2 * np.pi, 2)
            w += a * np.sin(nn * X + phi) * np.sin(mm * Y + psi)
    return w


class Spectral2D:
    def __init__(self, n: int, device: str = "cpu"):
        self.n = n
        self.device = torch.device(device)
        self.kx, self.ky, self.k2, self.k2_inv, self.dealias = _wavenumbers(n, self.device)

    def velocity(self, w_hat):
        psi_hat = w_hat * self.k2_inv
        ux = torch.fft.ifft2(-1j * self.ky * psi_hat).real   # -d_y psi
        uy = torch.fft.ifft2(1j * self.kx * psi_hat).real    #  d_x psi
        return ux, uy

    def adv_rhs(self, w_hat):
        """-(u . grad w) in spectral space, dealiased."""
        wh = w_hat * self.dealias
        ux, uy = self.velocity(wh)
        wx = torch.fft.ifft2(1j * self.kx * wh).real
        wy = torch.fft.ifft2(1j * self.ky * wh).real
        nl = -(ux * wx + uy * wy)
        return torch.fft.fft2(nl) * self.dealias

    def max_vel(self, w_hat) -> float:
        ux, uy = self.velocity(w_hat)
        return float(torch.sqrt(ux ** 2 + uy ** 2).max())

    def evolve(self, w0: np.ndarray, nu: float, advect: bool,
               t_final: float = T_FINAL, n_snap: int = N_SNAP) -> np.ndarray:
        """Returns (n_snap, n, n) float32, snapshots at uniform times incl. t=0."""
        n = self.n
        w_hat = torch.fft.fft2(torch.as_tensor(w0, dtype=torch.float64, device=self.device))
        snaps = [w0.astype(np.float32)]
        t_snap = np.linspace(0, t_final, n_snap)
        dx = 2 * np.pi / n

        if not advect:  # pure diffusion: exact
            for ts in t_snap[1:]:
                wt = torch.fft.ifft2(w_hat * torch.exp(-nu * self.k2 * ts)).real
                snaps.append(wt.cpu().numpy().astype(np.float32))
            return np.stack(snaps)

        t = 0.0
        for i in range(1, n_snap):
            t_target = t_snap[i]
            while t < t_target - 1e-12:
                dt = min(CFL * dx / max(self.max_vel(w_hat), 1e-8), t_target - t)
                if nu > 0:  # Strang: half diffusion, advection RK4, half diffusion
                    w_hat = w_hat * torch.exp(-nu * self.k2 * dt / 2)
                k1 = self.adv_rhs(w_hat)
                k2 = self.adv_rhs(w_hat + dt / 2 * k1)
                k3 = self.adv_rhs(w_hat + dt / 2 * k2)
                k4 = self.adv_rhs(w_hat + dt * k3)
                w_hat = w_hat + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if nu > 0:
                    w_hat = w_hat * torch.exp(-nu * self.k2 * dt / 2)
                t += dt
            snaps.append(torch.fft.ifft2(w_hat).real.cpu().numpy().astype(np.float32))
        return np.stack(snaps)
