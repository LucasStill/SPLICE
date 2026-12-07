"""Fairness adapter: wrap the ORIGINAL DISCOHouse so it exposes the same"""
import torch

class DISCOHouseAdapter:
    def __init__(self, disco, device, dim=1):
        self.m = disco
        self.device = device
        self.cfg = type("cfg", (), {"amp_channel": False})()
        self._dim = dim
        self._T0 = float(disco.default_integration_time)

    def eval(self):
        self.m.eval(); return self

    def parameters(self):
        return self.m.parameters()

    @torch.no_grad()
    def encode(self, context):
        """context: (B, L, C, nx) -> (theta (B,P), latent (B,Cb))."""
        sl = torch.tensor([0], device=context.device)
        theta_latent, _ = self.m.encode_theta_latent(context, sl)
        theta = self.m.decode_theta(theta_latent, self._dim)
        return theta, theta_latent

    @torch.no_grad()
    def step(self, u, theta, frac=1.0):
        """u: (B, C, nx); theta: (P,) or (B,P). Returns (B, C, nx)."""
        if u.ndim == 2:
            u = u.unsqueeze(0)
        B = u.shape[0]
        if theta.ndim == 1:
            theta = theta.unsqueeze(0).expand(B, -1)
        elif theta.shape[0] != B:
            theta = theta[:1].expand(B, -1)
        sl = torch.tensor([0], device=u.device)
        out, _ = self.m.solve_ode(u, theta.contiguous(), sl, dim=self._dim,
                                  integration_time=frac * self._T0, n_future_steps=1)
        return out[:, 0]
