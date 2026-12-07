"""Train the 1D library (NOS architecture with codebook)."""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.environ.get("NOS_ROOT", os.path.join(_ROOT, "nos"))]
import os
import sys, types, time, argparse, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
_tl = types.ModuleType('timm.layers')
class DropPath(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, x): return x
_tl.DropPath = DropPath; _tm = types.ModuleType('timm'); _tm.layers = _tl
sys.modules['timm'] = _tm; sys.modules['timm.layers'] = _tl
from src.operators.disco import DISCOHouse
from src.utils.database import RelativeL2
from torch.optim.lr_scheduler import _LRScheduler

CTX = 16
CFG = dict(n_states=1, hidden_dim=128, theta_dim=4, patch_size=16, ndims=[1], groups=1,
    processor_blocks=4, drop_path=0., num_heads=4, bias_type='rel', hpnn_head_hidden_dim=128,
    max_steps=1, atol=1e-6, rtol=1e-5, use_adjoint=False, solver='rk4', decoder_use_bias=True,
    principled_initialization=False, boundary_conditions='periodic', opnn_channels=8,
    opnn_bottleneck_multiplier=2, default_integration_time=0.1)

class Cos(_LRScheduler):
    def __init__(self, opt, w, t, mr=1e-3, last=-1):
        self.w=w; self.t=t; self.mr=mr; super().__init__(opt, last)
    def get_lr(self):
        e=self.last_epoch
        if e<=self.w: s=e/self.w if self.w>0 else 1.0
        else: p=min((e-self.w)/(self.t-self.w),1.0); s=self.mr+0.5*(1-self.mr)*(1+math.cos(math.pi*p))
        return [b*s for b in self.base_lrs]

def sample(data, fam_of_cfg, bs, rng, dev):
    """context window + one step (in domain: ctx and uin from the SAME family/cfg) + env_idx."""
    ncfg, ntraj, nt, nx = data.shape
    c=rng.integers(0,ncfg,bs)
    a=rng.integers(0,ntraj,bs); b=rng.integers(0,ntraj,bs)
    tc=rng.integers(0,nt-CTX,bs); ta=rng.integers(0,nt-1,bs)
    ctx=np.stack([data[ci,ai,t:t+CTX] for ci,ai,t in zip(c,a,tc)])
    uin=np.stack([data[ci,bi,t] for ci,bi,t in zip(c,b,ta)])
    utg=np.stack([data[ci,bi,t+1] for ci,bi,t in zip(c,b,ta)])
    env=torch.from_numpy(fam_of_cfg[c]).long().to(dev)
    ctx=torch.from_numpy(ctx).unsqueeze(2).float().to(dev)
    uin=torch.from_numpy(uin).unsqueeze(1).float().to(dev)
    utg=torch.from_numpy(utg).unsqueeze(1).float().to(dev)
    return ctx, uin, utg, env

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data", default="outputs/datak/train_K5.npz")
    p.add_argument("--out", default="outputs/v12_codebook1d")
    p.add_argument("--iters", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--codebook-prob", type=float, default=1.0)
    p.add_argument("--codebook-momentum", type=float, default=0.99)
    p.add_argument("--theta-dim", type=int, default=None, help="override theta_dim (match slib8 capacity; K8=8)")
    p.add_argument("--int-time", type=float, default=None, help="override default_integration_time (magnitude-regime knob; bare=1.0)")
    p.add_argument("--principled", action="store_true", help="principled_initialization=True -> DROP signed_sigmoid/theta_norm bounding (bare-style unbounded decoder)")
    p.add_argument("--smoke", action="store_true")
    args=p.parse_args(); dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    import os; os.makedirs(args.out, exist_ok=True)

    d=np.load(args.data); data=d["data"].astype(np.float32); coeffs=d["coeffs"].astype(np.float32)
    fam_of_cfg=np.argmax(np.abs(coeffs),1).astype(np.int64)
    num_env=int(fam_of_cfg.max())+1
    print(f"data {data.shape} num_environments(families)={num_env} counts={np.bincount(fam_of_cfg).tolist()}", flush=True)

    cfg=dict(CFG)
    if args.theta_dim is not None: cfg["theta_dim"]=args.theta_dim
    if args.int_time is not None: cfg["default_integration_time"]=args.int_time
    if args.principled: cfg["principled_initialization"]=True
    print(f"CFG int_time={cfg['default_integration_time']} principled_init={cfg['principled_initialization']} (bounding {'OFF' if cfg['principled_initialization'] else 'ON'})", flush=True)
    m=DISCOHouse(**cfg).to(dev); m.train()
    codebook=torch.randn(num_env, cfg["theta_dim"], device=dev)*0.02
    codebook_usage=torch.zeros(num_env, device=dev)

    opt=torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=args.lr, weight_decay=1e-6)
    n_it=60 if args.smoke else args.iters; sched=Cos(opt, args.warmup, n_it)
    loss_fn=RelativeL2(); sl=torch.tensor([0],device=dev)
    losses,cb_losses,t0=[],[],time.time()
    for it in range(n_it):
        ctx,uin,utg,env=sample(data,fam_of_cfg,args.batch_size,rng,dev)
        theta_latent,meta=m.encode_theta_latent(ctx,sl)
        mask=torch.rand(env.shape[0],device=dev) < args.codebook_prob
        theta_to_use=theta_latent.clone()
        if mask.any():
            emb=codebook[env[mask]]
            theta_to_use[mask]=theta_latent[mask]+(emb-theta_latent[mask]).detach()
            with torch.no_grad():
                for e in torch.unique(env[mask]):
                    sel=(env==e)&mask
                    if sel.any():
                        codebook[e]=args.codebook_momentum*codebook[e]+(1-args.codebook_momentum)*theta_latent[sel].mean(0).detach()
                        codebook_usage[e]+=sel.sum()
        theta=m.decode_theta(theta_to_use,1)
        yp,_=m.solve_ode(uin,theta,sl,1,integration_time=m.default_integration_time,n_future_steps=1,metadata=meta)
        rec=loss_fn(yp, utg.unsqueeze(1) if yp.dim()==4 and utg.dim()==3 else utg)
        cbl=torch.tensor(0.0,device=dev)
        if mask.any():
            cbl=F.mse_loss(theta_latent[mask], codebook[env[mask]].detach())
        loss=rec+0.5*cbl
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad],1.0)
        opt.step(); sched.step(); losses.append(rec.item()); cb_losses.append(float(cbl))
        if (it+1)%(20 if args.smoke else 500)==0:
            print(f"it {it+1}: rec {np.mean(losses[-500:]):.5f} cb {np.mean(cb_losses[-500:]):.5f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0):.0f}s", flush=True)
    torch.save({"model": m.state_dict(), "cfg": cfg, "codebook": codebook.cpu(),
                "codebook_usage": codebook_usage.cpu(), "num_environments": num_env,
                "fam_names": (["advection","diffusion","dispersion","nonlin_adv","decay"]+[f"fam{i}" for i in range(5,num_env)])[:num_env]},
               f"{args.out}/codebook1d_best.pt")
    print(f"done -> {args.out}/codebook1d_best.pt (rec {np.mean(losses[-500:]):.5f} cb {np.mean(cb_losses[-500:]):.5f})", flush=True)

if __name__=="__main__": main()
