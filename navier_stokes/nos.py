"""Access to the upstream neural operator splitting code (NOS) and the operator network.

SPLICE runs on top of the DISCOHouse operator network of the upstream repository
(https://github.com/LouisSerrano/neural-operator-splitting, MIT). Point NOS_ROOT at a checkout of the
pinned commit (see THIRD_PARTY.md); by default ./nos next to this repository is used.
"""
import os
import sys
import types

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOS_ROOT = os.environ.get("NOS_ROOT", os.path.join(ROOT, "nos"))
if NOS_ROOT not in sys.path:
    sys.path.insert(0, NOS_ROOT)

# The upstream network imports DropPath from timm; drop_path is 0 in every config we use, so an identity
# stand-in avoids the timm dependency when it is not installed.
try:
    import timm.layers  # noqa: F401
except Exception:
    _tl = types.ModuleType("timm.layers")

    class _DropPath(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

        def forward(self, x):
            return x

    _tl.DropPath = _DropPath
    _tm = types.ModuleType("timm")
    _tm.layers = _tl
    sys.modules["timm"] = _tm
    sys.modules["timm.layers"] = _tl

try:
    from src.operators.disco import DISCOHouse, vectors_to_parameters  # noqa: E402
except ImportError as e:  # pragma: no cover
    raise ImportError(f"cannot import the upstream NOS code from NOS_ROOT={NOS_ROOT}; see THIRD_PARTY.md") from e

# DISCOHouse configuration of the released NOS Navier-Stokes checkpoint; our networks use the same one.
CFG = dict(n_states=1, hidden_dim=128, theta_dim=4, patch_size=16, ndims=[2], groups=1, processor_blocks=4,
           drop_path=0.0, num_heads=4, bias_type="rel", hpnn_head_hidden_dim=32, max_steps=4, atol=1e-6,
           rtol=1e-5, use_adjoint=False, solver="rk4", decoder_use_bias=True, principled_initialization=False,
           boundary_conditions="periodic", opnn_channels=16, opnn_bottleneck_multiplier=2,
           default_integration_time=0.08)
THETA_DIM = CFG["theta_dim"]   # dimension of one operator code (library atom)
VSCALE = 10.0                  # fields are divided by this before entering the network


def device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_network(ckpt, dev):
    """Our trained network (train_network.py output: {'model': state_dict, ...}) in eval mode."""
    m = DISCOHouse(**CFG).to(dev)
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    m.load_state_dict(st["model"] if "model" in st else st)
    m.eval()
    return m


def load_released(ckpt, dev):
    """The released NOS checkpoint (Lightning last.ckpt). Returns (network, codebook) where the codebook holds
    the per-viscosity operator codes learned with labels."""
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    sd = st["state_dict"]
    cfg = dict(st["hyper_parameters"]["model_cfg"])
    m = DISCOHouse(**cfg).to(dev)
    m.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")})
    m.eval()
    return m, sd["codebook"].to(dev).float()
