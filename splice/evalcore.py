"""Shared evaluation core: one model loader, one canonical data shape, one"""
from __future__ import annotations

import numpy as np
import torch

from .model import Disco1D, DiscoConfig
from .model2d import Disco2D, Disco2DConfig
from .testtime import extract_dictionary, evaluate_trajectory

def load_model(ckpt_path: str, device):
    """Load a Disco1D or Disco2D checkpoint, dispatching on conv weight rank"""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    w = ck["model"].get("opnn.adapter_in.weight",
                        ck["model"].get("opnn.adapter_in.conv.weight"))
    if w.ndim == 4:
        cfg = {k: v for k, v in ck["cfg"].items()
               if k in Disco2DConfig.__dataclass_fields__}
        model, sdims = Disco2D(Disco2DConfig(**cfg)), 2
    else:
        cfg = {k: v for k, v in ck["cfg"].items()
               if k in DiscoConfig.__dataclass_fields__}
        model, sdims = Disco1D(DiscoConfig(**cfg)), 1
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, sdims

def canon_data(data: np.ndarray, spatial_dims: int) -> np.ndarray:
    """(cfg, traj, t, [C,] *spatial) -> channel dim guaranteed."""
    want = 4 + spatial_dims
    if data.ndim == want - 1:
        return data[:, :, :, None] if spatial_dims == 1 else \
            np.expand_dims(data, 3)
    if data.ndim != want:
        raise ValueError(f"data ndim {data.ndim}, expected {want-1} or {want} "
                         f"for spatial_dims={spatial_dims}")
    return data

def canon_traj(traj: np.ndarray, spatial_dims: int, device) -> torch.Tensor:
    """(t, [C,] *spatial) -> torch (t, C, *spatial) on device."""
    want = 2 + spatial_dims
    t = torch.from_numpy(traj)
    if t.ndim == want - 1:
        t = t.unsqueeze(1)
    elif t.ndim != want:
        raise ValueError(f"traj ndim {t.ndim}, expected {want-1} or {want}")
    return t.to(device)

def build_dictionary(model, train_npz: str, n_ops: int, device, spatial_dims: int,
                     batch: int = 32):
    train = np.load(train_npz)
    data = canon_data(train["data"], spatial_dims)
    return extract_dictionary(model, data, train["coeffs"],
                              n_ops=n_ops, device=device,
                              batch=batch if spatial_dims == 2 else 32)

def method_kwargs(method: str, args) -> dict:
    """Search kwargs from an argparse namespace (shared flag names)."""
    if method in ("beam", "beam_w", "router"):
        kw = dict(beam_width=args.beam_width, max_len=args.max_len)
        if getattr(args, "improvement", None) is not None:
            kw["improvement"] = args.improvement
        if getattr(args, "fit_steps", None) is not None:
            kw["fit_steps"] = args.fit_steps
        return kw
    if method == "uniform":
        kw = dict(n_trials=args.n_trials, max_len=args.max_len)
        if getattr(args, "fit_steps", None) is not None:
            kw["fit_steps"] = args.fit_steps
        return kw
    return {}

def eval_split(model, dictionary, trajs, coeffs, methods, args, device,
               spatial_dims, label=""):
    """The shared per split loop. trajs: (n, traj, t, [C,] *spatial) ndarray."""
    n = min(args.n_test, trajs.shape[0])
    out = {}
    for method in methods:
        errs, param_errs, subsets = [], [], []
        for i in range(n):
            traj = canon_traj(trajs[i, 0], spatial_dims, device)
            r = evaluate_trajectory(model, dictionary, traj,
                                    horizon=args.horizon, method=method,
                                    scheme=args.scheme,
                                    **method_kwargs(method, args))
            errs.append(r["nrmse"])
            if r["est_coeffs"] is not None:
                param_errs.append(np.abs(np.array(r["est_coeffs"]) - coeffs[i]))
                subsets.append(r["subset"])
        entry = {"nrmse_mean": float(np.mean(errs)),
                 "nrmse_median": float(np.median(errs))}
        if param_errs:
            entry["param_mae"] = np.mean(param_errs, axis=0).tolist()
            mixed = sum(1 for s in subsets
                        if len({bool(dictionary["coeffs"][j, 0] > 0)
                                for j in s}) == 2)
            entry["frac_mixed_subsets"] = mixed / len(subsets)
        out[method] = entry
        print(f"{label:>14s} | {method:>8s} | NRMSE {entry['nrmse_mean']:.4f} "
              f"(median {entry['nrmse_median']:.4f})"
              + (f" | param MAE {entry.get('param_mae')} "
                 f"| mixed {entry.get('frac_mixed_subsets', 0):.0%}"
                 if param_errs else ""))
    return out
