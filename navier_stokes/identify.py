"""Label-free identification of library operators against exact reference solvers.

Each code is applied alone to a few Euler initial conditions and compared with the exact Euler and diffusion
evolutions (spectral solver), over a grid of time scales and viscosities. A code is identified as the family
with the lowest relative error if that error is below the family's null threshold: the 5th percentile of the
same error for random codes on the same network.
"""
import numpy as np
import torch

from .nos import VSCALE
from .spectral2d import N_SNAP, T_FINAL, Spectral2D, euler_ic

DT2D = T_FINAL / N_SNAP
NU_GRID = np.geomspace(1e-4, 1e-2, 7)
SCALES = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def probes(seed, res, n=3):
    rng = np.random.default_rng(seed)
    return np.stack([euler_ic(rng, res) for _ in range(n)]).astype(np.float32)


@torch.no_grad()
def fingerprint(net, code, probes_np, dev, steps=3):
    """Returns (family, nu, best error, euler error, diffusion error) for one code."""
    sl = torch.tensor([[0]], device=dev)
    theta = net.decode_theta(code.unsqueeze(0), 2)
    sp = Spectral2D(probes_np.shape[-1], device="cpu")
    outs = []
    u = torch.from_numpy(probes_np).unsqueeze(1).float().to(dev) / VSCALE
    for _ in range(steps):
        pr, _ = net.solve_ode(u, theta.expand(u.shape[0], -1), sl.expand(u.shape[0], -1), 2,
                              integration_time=net.default_integration_time, n_future_steps=1)
        u = pr[:, 0] if pr.dim() == 5 else pr
        outs.append(u[:, 0].cpu().numpy() * VSCALE)
    traj = np.stack([np.concatenate([[probes_np[p]], np.stack([outs[s][p] for s in range(steps)])])
                     for p in range(len(probes_np))])

    def rel(ref):
        return np.sqrt(((traj - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-9)

    # Euler has no free parameter, so a time-scale grid absorbs the network's integration-time convention;
    # the same grid is used for diffusion.
    best = ("euler", None, np.inf)
    for sc in SCALES:
        ref = np.stack([sp.evolve(p, nu=0.0, advect=True, t_final=steps * DT2D * sc, n_snap=steps + 1)
                        for p in probes_np])
        e = float(rel(ref))
        if e < best[2]:
            best = ("euler", sc, e)
    euler_err = best[2]
    diff_err = np.inf
    for nu in NU_GRID:
        for sc in SCALES:
            ref = np.stack([sp.evolve(p, nu=float(nu), advect=False, t_final=steps * DT2D * sc, n_snap=steps + 1)
                            for p in probes_np])
            e = float(rel(ref))
            diff_err = min(diff_err, e)
            if e < best[2]:
                best = ("diffusion", float(nu), e)
    return best[0], best[1], best[2], float(euler_err), float(diff_err)


def null_thresholds(net, n_atoms, ldim, probes_np, dev, n_models=4):
    """Per-family 5th percentile of the fingerprint error for random codes (seeded)."""
    eul, dif = [], []
    for s in range(n_models):
        torch.manual_seed(2000 + s)
        lat = 0.3 * torch.randn(n_atoms, ldim, device=dev)
        for i in range(n_atoms):
            _, _, _, ee, de = fingerprint(net, lat[i], probes_np, dev)
            eul.append(ee)
            dif.append(de)
    return {"euler": float(np.percentile(eul, 5)), "diffusion": float(np.percentile(dif, 5))}


def identify(net, atoms, probes_np, thresholds, dev):
    """Returns (recovered families, per-atom records)."""
    recs = []
    for i in range(len(atoms)):
        fam, nu, err, ee, de = fingerprint(net, atoms[i].detach().to(dev), probes_np, dev)
        real = fam if err < thresholds[fam] else None
        recs.append({"atom": i, "family": real, "closest": fam, "err": round(float(err), 4),
                     "euler_err": round(ee, 4), "diffusion_err": round(de, 4)})
    return sorted({r["family"] for r in recs if r["family"]}), recs
