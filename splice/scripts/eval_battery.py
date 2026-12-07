"""Zero shot composition on the nine unseen equations (Table 1)."""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.environ.get("NOS_ROOT", os.path.join(_ROOT, "nos"))]
import os
import sys, types, argparse, json, os
import numpy as np, torch, torch.nn as nn
_tl = types.ModuleType('timm.layers')
class DropPath(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, x): return x
_tl.DropPath = DropPath; _tm = types.ModuleType('timm'); _tm.layers = _tl
sys.modules['timm'] = _tm; sys.modules['timm.layers'] = _tl
from src.operators.disco import DISCOHouse
from nos_adapter import DISCOHouseAdapter
from splice.evalcore import build_dictionary, canon_data, eval_split

NAMED = ["burgers", "kdv", "mkdv", "allen_cahn", "adv_react", "damped_kdv", "hyper_kdv",
         "kdv_burgers_decay", "adv_diff_decay_hyper"]

def load_disco(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ck['cfg'] if 'cfg' in ck else __import__('omegaconf').OmegaConf.to_container(
        ck['hyper_parameters']['model_cfg'], resolve=True)
    keep = {'n_states','hidden_dim','theta_dim','patch_size','ndims','groups','processor_blocks',
            'drop_path','num_heads','bias_type','hpnn_head_hidden_dim','max_steps','atol','rtol',
            'use_adjoint','solver','decoder_use_bias','principled_initialization','boundary_conditions',
            'opnn_channels','opnn_bottleneck_multiplier','default_integration_time'}
    m = DISCOHouse(**{k: v for k, v in cfg.items() if k in keep}).to(dev)
    sd = ck['model'] if 'model' in ck else {k[6:]: v for k, v in ck['state_dict'].items() if k.startswith('model.')}
    m.load_state_dict(sd, strict=False); m.eval()
    return m

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--train-npz", required=True)
    p.add_argument("--data-dir", default="outputs/datalib"); p.add_argument("--n-ops", type=int, default=32)
    p.add_argument("--label", default="theirs"); p.add_argument("--out", required=True)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disco = load_disco(args.ckpt, dev)
    model = DISCOHouseAdapter(disco, dev, dim=1)
    diction = build_dictionary(model, args.train_npz, args.n_ops, dev, 1, batch=8)
    print(f"[{args.label}] dict {diction['thetas'].shape[0]} ops", flush=True)

    ea = argparse.Namespace(n_test=8, horizon=16, scheme="strang", beam_width=4,
                            max_len=3, improvement=0.0, fit_steps=4, n_trials=100)
    per_eq = {}
    for name in NAMED:
        f = f"{args.data_dir}/combo_named_{name}.npz"
        if not os.path.exists(f):
            print(f"  {name}: MISSING {f}", flush=True); continue
        test = np.load(f); trajs = canon_data(test["data"], 1)
        r = eval_split(model, diction, trajs, test["coeffs"], ["beam"], ea, dev, 1, label=name)
        per_eq[name] = r["beam"]["nrmse_mean"]
        print(f"  {name:>22s}: beam NRMSE {per_eq[name]:.4f}", flush=True)
    mean = float(np.mean(list(per_eq.values()))) if per_eq else None
    print(f"\n[{args.label}] BATTERY mean {mean:.4f} over {len(per_eq)} systems", flush=True)
    json.dump({"label": args.label, "per_equation": per_eq, "mean": mean}, open(args.out, "w"), indent=2)
    print("->", args.out, flush=True)

if __name__ == "__main__":
    main()
