"""K-family 1D dataset for the compositional scaling study (Exp-1).

    u_t = -v u_x + beta u_xx - gamma u_xxx - alpha (u^2)_x - kappa u

Five physics families, one coefficient each (coeff vector = (v, beta, gamma, alpha, kappa)):
  F1 advection   v     in [0.1, 2.0]
  F2 diffusion   beta  in [0.01, 0.4]
  F3 dispersion  gamma in [0.1, 1.0]
  F4 nonlin adv  alpha in [0.1, 0.5]
  F5 decay       kappa in [0.1, 1.0]

Solver: Fourier pseudo-spectral. All linear terms via the EXACT propagator
exp(L dt) with L(k) = -i k v - beta k^2 + i gamma k^3 - kappa; the nonlinear
term (F4) via Strang split around RK4 substeps with 2/3 dealiasing and a
CFL-based internal dt. Pure trajectories of F1/F2/F3/F5 are exact.

Shared grid so operators compose across families: l=16, nx=256, T=4, nt=100
(dt=0.04). Train sets: pure families only (exactly one nonzero coefficient).
Test sets: unseen pairs / triples with all coefficients in training ranges.

  python -m splice.families --out outputs/datak --k-values 2 3 4 5
"""
from __future__ import annotations

import itertools

import numpy as np

from .data import fractal_ic  # same power-law ICs as the adv-diff benchmark

L_DOMAIN = 16.0
NX = 256
NT = 100
T_FINAL = 4.0
DT = T_FINAL / NT

RANGES = {  # family index -> (name, coeff position, low, high)
    0: ("advection", 0, 0.1, 2.0),
    1: ("diffusion", 1, 0.01, 0.4),
    2: ("dispersion", 2, 0.1, 1.0),
    3: ("nonlin_adv", 3, 0.1, 0.5),
    4: ("decay", 4, 0.1, 1.0),
    5: ("hyperdiff", 5, 0.0005, 0.005),    # -delta u_xxxx (exact propagator)
    6: ("cubic_adv", 6, 0.05, 0.3),        # -eps d/dx (u^3)  (mKdV-type)
    7: ("reaction", 7, 0.1, 1.0),          # +rho (u - u^3)   (bistable)
}
N_COEFFS = 8
# the five families of the original compositional study (Table 2, 1D discovery); families 5..7 extend the
# library for Table 1
BASE_RANGES = {k: v for k, v in RANGES.items() if k < 5}

# named systems for the zero-shot library battery: {name: {coeff_pos: value}}
NAMED_SYSTEMS = {
    "burgers":    {1: 0.10, 3: 0.40},
    "kdv":        {1: 0.02, 2: 0.50, 3: 0.40},
    "mkdv":       {1: 0.02, 2: 0.50, 6: 0.20},
    "allen_cahn": {1: 0.05, 7: 0.80},
    "adv_react":  {0: 1.00, 7: 0.60},
    "damped_kdv": {2: 0.50, 3: 0.40, 4: 0.30},
    "hyper_kdv":  {2: 0.50, 3: 0.40, 5: 0.002},
    # 4-term systems (composition-depth test; eval with max_len 4)
    "kdv_burgers_decay": {1: 0.15, 2: 0.50, 3: 0.40, 4: 0.30},
    "adv_diff_decay_hyper": {0: 1.00, 1: 0.20, 4: 0.50, 5: 0.002},
}


def _k(nx=NX, length=L_DOMAIN):
    return 2.0 * np.pi * np.fft.rfftfreq(nx, d=length / nx)


def evolve_k(u0: np.ndarray, coeffs: np.ndarray, nt: int = NT, dt: float = DT) -> np.ndarray:
    """coeffs = (v, beta, gamma, alpha, kappa[, delta, eps, rho]).
    Linear terms exact via propagator; quadratic/cubic advection and bistable
    reaction via RK4 with dealiasing (2/3 quadratic, 1/2 when cubic terms are
    active) and a CFL/stiffness-based internal dt. Returns (nt, nx) float32."""
    c = np.zeros(N_COEFFS)
    c[:len(coeffs)] = [float(x) for x in coeffs]
    v, beta, gamma, alpha, kappa, delta, eps, rho = c
    nx = u0.shape[-1]
    k = _k(nx)
    Lsym = -1j * k * v - beta * k ** 2 + 1j * gamma * k ** 3 - kappa - delta * k ** 4
    cubic = (eps != 0.0) or (rho != 0.0)
    cut = nx // 4 if cubic else nx // 3
    dealias = (np.arange(k.size) < cut).astype(np.float64)

    u_hat = np.fft.rfft(u0)
    out = [u0.astype(np.float32)]
    has_nlin = (alpha != 0.0) or cubic

    def nlin(uh):
        u = np.fft.irfft(uh * dealias, n=nx)
        r = np.zeros_like(uh)
        if alpha:
            r = r - alpha * 1j * k * np.fft.rfft(u * u)
        if eps:
            r = r - eps * 1j * k * np.fft.rfft(u ** 3)
        if rho:
            r = r + rho * np.fft.rfft(u - u ** 3)
        return r * dealias

    for _ in range(nt - 1):
        if not has_nlin:
            u_hat = u_hat * np.exp(Lsym * dt)
        else:
            u = np.fft.irfft(u_hat, n=nx)
            umax = max(np.abs(u).max(), 1e-9)
            kmax = k[-1] * (0.5 if cubic else 2 / 3)
            adv_scale = (alpha * 2 * umax + eps * 3 * umax ** 2) * kmax
            stiff = rho * (1 + 3 * umax ** 2)
            dt_int = min(dt, 0.4 / max(adv_scale, stiff, 1e-9))
            m = max(1, int(np.ceil(dt / dt_int)))
            h = dt / m
            E = np.exp(Lsym * h / 2)
            for _s in range(m):
                u_hat = u_hat * E                     # half linear (exact)
                k1 = nlin(u_hat)                      # RK4 on nonlinear terms
                k2 = nlin(u_hat + h / 2 * k1)
                k3 = nlin(u_hat + h / 2 * k2)
                k4 = nlin(u_hat + h * k3)
                u_hat = u_hat + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                u_hat = u_hat * E                     # half linear (exact)
        out.append(np.fft.irfft(u_hat, n=nx).astype(np.float32))
    return np.stack(out)


def _sample_coeff(fam: int, rng) -> float:
    _, _, lo, hi = RANGES[fam]
    return float(rng.uniform(lo, hi))


def make_pure_split(families: list[int], n_configs_total: int, n_traj: int = 2,
                    seed: int = 0, nt: int = NT):
    """Training data: pure families only, budget split evenly across families."""
    rng = np.random.default_rng(seed)
    per = n_configs_total // len(families)
    data = np.empty((per * len(families), n_traj, nt, NX), dtype=np.float32)
    coeffs = np.zeros((per * len(families), N_COEFFS), dtype=np.float32)
    i = 0
    for fam in families:
        pos = RANGES[fam][1]
        for _ in range(per):
            c = np.zeros(N_COEFFS)
            c[pos] = _sample_coeff(fam, rng)
            coeffs[i] = c
            for j in range(n_traj):
                data[i, j] = evolve_k(fractal_ic(rng, nx=NX), c, nt=nt)
            i += 1
    return data, coeffs


def make_mixed_split(fams: list[int], n_configs: int, seed: int = 0, nt: int = NT):
    """Training data with COMBOS: each config activates a random PAIR of
    families (both coefficients sampled from training ranges). Used for the
    coverage-as-solution test on the nonlinear frontier: does putting
    interactions in the training set fix what pure-family training cannot?"""
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(fams, 2))
    data = np.empty((n_configs, 2, nt, NX), dtype=np.float32)
    coeffs = np.zeros((n_configs, N_COEFFS), dtype=np.float32)
    for i in range(n_configs):
        pair = pairs[rng.integers(len(pairs))]
        c = np.zeros(N_COEFFS)
        for fam in pair:
            c[RANGES[fam][1]] = _sample_coeff(fam, rng)
        coeffs[i] = c
        for j in range(2):
            data[i, j] = evolve_k(fractal_ic(rng, nx=NX), c, nt=nt)
    return data, coeffs


def make_combo_split(fams: tuple[int, ...], n_configs: int, seed: int = 0, nt: int = NT):
    """Test data: several families active simultaneously (unseen combos)."""
    rng = np.random.default_rng(seed)
    data = np.empty((n_configs, 1, nt, NX), dtype=np.float32)
    coeffs = np.zeros((n_configs, N_COEFFS), dtype=np.float32)
    for i in range(n_configs):
        c = np.zeros(N_COEFFS)
        for fam in fams:
            c[RANGES[fam][1]] = _sample_coeff(fam, rng)
        coeffs[i] = c
        data[i, 0] = evolve_k(fractal_ic(rng, power=3.0), c, nt=nt)
    return data, coeffs


def combo_name(fams) -> str:
    return "+".join(RANGES[f][0] for f in fams)


if __name__ == "__main__":
    import argparse, os
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/datak")
    p.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--n-train-total", type=int, default=2000,
                   help="fixed TOTAL config budget per K (fair comparison)")
    p.add_argument("--n-test", type=int, default=8)
    p.add_argument("--max-triples", type=int, default=4)
    p.add_argument("--f4-hi", type=float, default=0.5,
                   help="upper bound of the nonlinear-advection coefficient (Stage-1 coverage: 1.5 = 3x)")
    p.add_argument("--tag", default="", help="suffix for output filenames")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix-frac", type=float, default=0.0,
                   help="fraction of the training budget spent on 2-family "
                        "COMBO configs (nonlinear interactions in training)")
    p.add_argument("--library", action="store_true",
                   help="library-scaling mode: train_K8 (8 pure families) + the "
                        "NAMED_SYSTEMS zero-shot battery (coefficients jittered "
                        "10 percent per test case)")
    p.add_argument("--burgers", action="store_true",
                   help="generate ONLY the Burgers shock-regime test combos "
                        "(fam 1 diffusion + fam 3 nonlin-adv): combo_burgershard "
                        "(steep gradients, coefficients inside training ranges) "
                        "and combo_burgersextrap (alpha beyond training)")
    args = p.parse_args()
    RANGES[3] = ("nonlin_adv", 3, 0.1, args.f4_hi)
    os.makedirs(args.out, exist_ok=True)

    if args.library:
        fams = list(range(8))
        d, c = make_pure_split(fams, args.n_train_total, seed=args.seed + 8)
        np.savez_compressed(f"{args.out}/train_K8{args.tag}.npz", data=d, coeffs=c,
                            families=np.array(fams))
        print(f"train_K8{args.tag}:", d.shape, "finite", bool(np.isfinite(d).all()))
        rng = np.random.default_rng(args.seed + 999)
        for name, spec in NAMED_SYSTEMS.items():
            d = np.empty((args.n_test, 1, NT, NX), dtype=np.float32)
            c = np.zeros((args.n_test, N_COEFFS), dtype=np.float32)
            for i in range(args.n_test):
                cc = np.zeros(N_COEFFS)
                for pos, val in spec.items():
                    cc[pos] = val * rng.uniform(0.9, 1.1)   # 10% jitter
                c[i] = cc
                d[i, 0] = evolve_k(fractal_ic(rng, power=3.0), cc)
            fams_active = np.array(sorted(spec.keys()))
            print(f"combo_named_{name}: {d.shape} finite={bool(np.isfinite(d).all())} "
                  f"|u|max={np.abs(d).max():.2f} fams={fams_active.tolist()}")
            np.savez_compressed(f"{args.out}/combo_named_{name}.npz", data=d,
                                coeffs=c, families=fams_active)
        raise SystemExit(0)

    if args.burgers:
        rng = np.random.default_rng(args.seed + 777)
        for name, (a_lo, a_hi), (b_lo, b_hi) in [
                ("burgershard", (0.35, 0.5), (0.05, 0.15)),     # in-range, steep
                ("burgersextrap", (0.6, 1.0), (0.10, 0.20))]:   # alpha OOD
            d = np.empty((args.n_test, 1, NT, NX), dtype=np.float32)
            c = np.zeros((args.n_test, N_COEFFS), dtype=np.float32)
            for i in range(args.n_test):
                cc = np.zeros(N_COEFFS)
                cc[3] = rng.uniform(a_lo, a_hi)   # alpha (nonlin adv)
                cc[1] = rng.uniform(b_lo, b_hi)   # beta (viscosity)
                c[i] = cc
                d[i, 0] = evolve_k(fractal_ic(rng, power=3.0), cc)
            gmax = float(np.abs(np.gradient(d, axis=3)).max())
            print(f"combo_{name}: {d.shape} finite={np.isfinite(d).all()} "
                  f"max|grad|={gmax:.1f}")
            np.savez_compressed(f"{args.out}/combo_{name}.npz", data=d, coeffs=c,
                                families=np.array([1, 3]))
        raise SystemExit(0)

    for K in args.k_values:
        fams = list(range(K))
        n_mix = int(args.n_train_total * args.mix_frac)
        d, c = make_pure_split(fams, args.n_train_total - n_mix, seed=args.seed + K)
        if n_mix > 0:
            dm, cm = make_mixed_split(fams, n_mix, seed=args.seed + 50 + K)
            d, c = np.concatenate([d, dm]), np.concatenate([c, cm])
        np.savez_compressed(f"{args.out}/train_K{K}{args.tag}.npz", data=d, coeffs=c,
                            families=np.array(fams))
        print(f"train_K{K}{args.tag}:", d.shape, f"({n_mix} mixed)",
              "families", [RANGES[f][0] for f in fams])

    # test combos over the FULL family set (each K-model is evaluated on the
    # combos its training families cover)
    all_pairs = list(itertools.combinations(range(5), 2))
    triples = list(itertools.combinations(range(5), 3))[: args.max_triples]
    for fams in all_pairs + triples:
        d, c = make_combo_split(fams, args.n_test, seed=args.seed + 100 + hash(fams) % 1000)
        tag = "_".join(f"F{f+1}" for f in fams)
        np.savez_compressed(f"{args.out}/combo_{tag}.npz", data=d, coeffs=c,
                            families=np.array(fams))
        print(f"combo_{tag} ({combo_name(fams)}):", d.shape)
