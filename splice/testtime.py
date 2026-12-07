"""Test time generalization via neural operator splitting (Serrano et al. 2026)."""
from __future__ import annotations

import numpy as np
import torch

from .model import Disco1D

@torch.no_grad()
def extract_dictionary(model: Disco1D, data: np.ndarray, coeffs: np.ndarray,
                       n_ops: int = 256, t0: int = 0, context_len: int = 16,
                       device=None, seed: int = 0, batch: int = 64):
    """data: CANONICAL (n_cfg, n_traj, nt, C, *spatial), channel dim present"""
    device = device or next(model.parameters()).device
    n_cfg = data.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_cfg, size=min(n_ops, n_cfg), replace=False)
    thetas, latents = [], []
    for s in range(0, len(idx), batch):
        chunk = idx[s:s + batch]
        ctx = torch.from_numpy(data[chunk, 0, t0:t0 + context_len])
        if ctx.ndim == 3:
            ctx = ctx.unsqueeze(2)
        ctx = ctx.to(device)
        th, la = model.encode(ctx)
        thetas.append(th.cpu())
        latents.append(la.cpu())
    return {
        "thetas": torch.cat(thetas),
        "latents": torch.cat(latents),
        "coeffs": torch.from_numpy(coeffs[idx].copy()),
        "indices": torch.from_numpy(idx),
    }

def lie_step(model: Disco1D, u: torch.Tensor, thetas: list[torch.Tensor],
             weights=None) -> torch.Tensor:
    """u_{t+1} = f_m^{w_m dt} o ... o f_1^{w_1 dt} (u_t). weights=None -> all 1."""
    ws = list(weights) if weights is not None else [1.0] * len(thetas)
    for th, w in zip(thetas, ws):
        u = model.step(u, th.expand(u.shape[0], -1), w)
    return u

def strang_step(model: Disco1D, u: torch.Tensor, thetas: list[torch.Tensor],
                weights=None) -> torch.Tensor:
    """Symmetric weighted Strang. For a (near-)linear generator, integrating for"""
    ws = list(weights) if weights is not None else [1.0] * len(thetas)
    if len(thetas) == 1:
        return model.step(u, thetas[0].expand(u.shape[0], -1), ws[0])
    for th, w in zip(thetas[:-1], ws[:-1]):
        u = model.step(u, th.expand(u.shape[0], -1), 0.5 * w)
    u = model.step(u, thetas[-1].expand(u.shape[0], -1), ws[-1])
    for th, w in zip(reversed(thetas[:-1]), reversed(ws[:-1])):
        u = model.step(u, th.expand(u.shape[0], -1), 0.5 * w)
    return u

STEP_FNS = {"lie": lie_step, "strang": strang_step}

def nrmse(pred: torch.Tensor, target: torch.Tensor, dims=(-1,)) -> torch.Tensor:
    return ((pred - target).pow(2).sum(dims).sqrt() /
            (target.pow(2).sum(dims).sqrt() + 1e-12))

@torch.no_grad()
def fit_error(model: Disco1D, thetas: list[torch.Tensor], context: torch.Tensor,
              scheme: str = "strang", fit_steps: int = 1, weights=None) -> float:
    """L(S): teacher forced NRMSE over context windows. fit_steps=1 is the paper's"""
    u = context[:-fit_steps]
    u_tg = context[fit_steps:]
    for _ in range(fit_steps):
        u = STEP_FNS[scheme](model, u, thetas, weights)
    return nrmse(u.flatten(1), u_tg.flatten(1)).mean().item()

@torch.no_grad()
def uniform_search(model: Disco1D, dictionary: dict, context: torch.Tensor,
                   n_trials: int = 100, max_len: int = 4, scheme: str = "strang",
                   seed: int = 0, fit_steps: int = 1):
    rng = np.random.default_rng(seed)
    thetas = dictionary["thetas"].to(context.device)
    N = thetas.shape[0]
    best = (None, float("inf"))
    for _ in range(n_trials):
        m = rng.integers(1, max_len + 1)
        subset = list(rng.choice(N, size=min(m, N), replace=False))
        err = fit_error(model, [thetas[i] for i in subset], context, scheme, fit_steps)
        if err < best[1]:
            best = (subset, err)
    return {"subset": best[0], "fit_error": best[1]}

@torch.no_grad()
def beam_search(model: Disco1D, dictionary: dict, context: torch.Tensor,
                beam_width: int = 4, max_len: int = 5, improvement: float = 0.05,
                scheme: str = "strang", verbose: bool = False, fit_steps: int = 1):
    thetas = dictionary["thetas"].to(context.device)
    N = thetas.shape[0]

    scores = [(fit_error(model, [thetas[i]], context, scheme, fit_steps), (i,)) for i in range(N)]
    scores.sort(key=lambda x: x[0])
    beam = scores[:beam_width]
    best_err, best_subset = beam[0]
    history = [best_err]
    if verbose:
        print(f"  m=1 best {best_err:.4f} {best_subset}")

    for m in range(2, max_len + 1):
        cands = []
        seen = set()
        for err_s, subset in beam:
            for j in range(N):
                if j in subset:
                    continue
                key = tuple(sorted(subset + (j,)))
                if key in seen:
                    continue
                seen.add(key)
                e = fit_error(model, [thetas[i] for i in subset + (j,)], context, scheme, fit_steps)
                cands.append((e, subset + (j,)))
        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        beam = cands[:beam_width]
        history.append(beam[0][0])
        if verbose:
            print(f"  m={m} best {beam[0][0]:.4f} {beam[0][1]}")
        if beam[0][0] > best_err * (1 - improvement):
            break
        best_err, best_subset = beam[0]

    return {"subset": list(best_subset), "fit_error": best_err, "history": history}

@torch.no_grad()
def rollout(model: Disco1D, u0: torch.Tensor, thetas: list[torch.Tensor],
            horizon: int, scheme: str = "strang", weights=None) -> torch.Tensor:
    """u0: (C, nx). Returns (H, C, nx)."""
    u = u0.unsqueeze(0)
    out = []
    for _ in range(horizon):
        u = STEP_FNS[scheme](model, u, thetas, weights)
        out.append(u.squeeze(0).clone())
    return torch.stack(out)

@torch.no_grad()
def refine_weights(model, thetas, context, scheme: str = "strang", fit_steps: int = 1,
                   grid=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0), passes: int = 2):
    """Greedy coordinate search over per operator time weights (Stage 2 idea:"""
    ws = [1.0] * len(thetas)
    best = fit_error(model, thetas, context, scheme, fit_steps, ws)
    for _ in range(passes):
        for i in range(len(thetas)):
            for g in grid:
                trial = list(ws); trial[i] = g
                e = fit_error(model, thetas, context, scheme, fit_steps, trial)
                if e < best - 1e-9:
                    best, ws = e, trial
    return ws, best

@torch.no_grad()
def norm_growth(model, u0: torch.Tensor, thetas, steps: int = 8,
                scheme: str = "strang", weights=None) -> float:
    """Divergence guard: norm growth of a short rollout (>~3 means unstable)."""
    u = u0.unsqueeze(0)
    n0 = float(u.norm())
    for _ in range(steps):
        u = STEP_FNS[scheme](model, u, thetas, weights)
        if not torch.isfinite(u).all():
            return float("inf")
    return float(u.norm()) / (n0 + 1e-12)

@torch.no_grad()
def rollout_vanilla(model: Disco1D, context: torch.Tensor, horizon: int) -> torch.Tensor:
    """Original DISCO baseline: encode the OOD context directly, single operator."""
    theta, _ = model.encode(context.unsqueeze(0))
    return rollout(model, context[-1], [theta.squeeze(0)], horizon)

@torch.no_grad()
def evaluate_trajectory(model: Disco1D, dictionary: dict, traj: torch.Tensor,
                        context_len: int = 16, horizon: int = 34,
                        method: str = "beam", scheme: str = "strang", **kw):
    """traj: (nt, C, nx) one OOD test trajectory. Returns metrics dict."""
    context = traj[:context_len]
    target = traj[context_len:context_len + horizon]
    horizon = target.shape[0]

    if method == "beam_w":
        res = beam_search(model, dictionary, context, scheme=scheme, **kw)
        thetas = [dictionary["thetas"][i].to(traj.device) for i in res["subset"]]
        ws, fe = refine_weights(model, thetas, context, scheme=scheme,
                                fit_steps=kw.get("fit_steps", 1))
        pred = rollout(model, context[-1], thetas, horizon, scheme, ws)
        err = nrmse(pred.flatten(0), target.flatten(0)).item()
        est = (dictionary["coeffs"][res["subset"]] *
               torch.tensor(ws).unsqueeze(1)).sum(0)
        return {"nrmse": err, "subset": res["subset"], "fit_error": fe,
                "est_coeffs": est.tolist(), "weights": ws}

    if method == "router":
        fit_steps = kw.get("fit_steps", 1)
        scheme_kw = kw.get("scheme", scheme)
        theta_v, _ = model.encode(context.unsqueeze(0))
        fit_v = fit_error(model, [theta_v.squeeze(0)], context, scheme_kw, fit_steps)
        res_b = beam_search(model, dictionary, context, scheme=scheme_kw,
                            **{k: v for k, v in kw.items() if k != "scheme"})
        thetas_b = [dictionary["thetas"][i].to(traj.device) for i in res_b["subset"]]
        pick_vanilla = fit_v <= res_b["fit_error"]
        guard = ""
        g_v = norm_growth(model, context[-1], [theta_v.squeeze(0)], scheme=scheme_kw)
        g_b = norm_growth(model, context[-1], thetas_b, scheme=scheme_kw)
        if pick_vanilla and g_v > 3.0 and g_b <= 3.0:
            pick_vanilla, guard = False, "guard:vanilla_divergent"
        elif (not pick_vanilla) and g_b > 3.0 and g_v <= 3.0:
            pick_vanilla, guard = True, "guard:beam_divergent"
        elif g_v > 3.0 and g_b > 3.0:
            guard = "guard:both_divergent"
            pick_vanilla = g_v <= g_b
        if pick_vanilla:
            pred = rollout(model, context[-1], [theta_v.squeeze(0)], horizon, scheme_kw)
            err = nrmse(pred.flatten(0), target.flatten(0)).item()
            return {"nrmse": err, "subset": None, "fit_error": fit_v,
                    "est_coeffs": None, "router_choice": "vanilla", "guard": guard}
        pred = rollout(model, context[-1], thetas_b, horizon, scheme_kw)
        err = nrmse(pred.flatten(0), target.flatten(0)).item()
        est = dictionary["coeffs"][res_b["subset"]].sum(0)
        return {"nrmse": err, "subset": res_b["subset"], "fit_error": res_b["fit_error"],
                "est_coeffs": est.tolist(), "router_choice": "beam", "guard": guard}

    if method == "beam":
        res = beam_search(model, dictionary, context, scheme=scheme, **kw)
    elif method == "uniform":
        res = uniform_search(model, dictionary, context, scheme=scheme, **kw)
    elif method == "vanilla":
        pred = rollout_vanilla(model, context, horizon)
        err = nrmse(pred.flatten(0), target.flatten(0)).item()
        return {"nrmse": err, "subset": None, "est_coeffs": None, "fit_error": None}
    else:
        raise ValueError(method)

    thetas = [dictionary["thetas"][i].to(traj.device) for i in res["subset"]]
    pred = rollout(model, context[-1], thetas, horizon, scheme)
    err = nrmse(pred.flatten(0), target.flatten(0)).item()
    est = dictionary["coeffs"][res["subset"]].sum(0)
    return {"nrmse": err, "subset": res["subset"], "fit_error": res["fit_error"],
            "est_coeffs": est.tolist()}
