"""FunBCS: Function Space Backward-Consistent Sampling (Algorithm 1).

At every noise level sigma_k, FunBCS optimizes the *input* v of the denoiser D_theta so that the denoised
estimate D_theta(v, sigma_k) is consistent with the sparse observations through the neural operator
surrogate G_phi, starting from the current noisy state a_k:

    v <- argmin_v  obs_loss( G_phi(D_theta(v, sigma_k)) )      (F(t_k) Adam steps, v initialized at a_k)

and then re-noises the denoised estimate with the Gaussian random field (GRF) noise the prior was trained on:

    a_{k-1} = D_theta(v, sigma_k) + sigma_{k-1} * xi,    xi ~ N(0, K).

The number of steps F(t_k) at each noise level is set by the scheduling function (generation/scheduler.py),
or is K at every level when no schedule is given. The diffusion prior, the surrogate, the observations and
the noise levels are those of DDIS (generation/daps.py); only the update at each noise level differs.

Config block:

    guidance:
      type: funbcs
      surrogate_type: fno_pad
      funbcs:
        num_steps: 80          # K, steps per noise level of the uniform allocation (M = N K in accuracy mode)
        lr: 0.03               # Adam learning rate
        weights: [0.0, 1.0]    # observation-loss weight per channel (coefficient, solution)
        schedule: {...}        # scheduling function, see generation/scheduler.py; null = uniform allocation
      annealing:               # the N noise levels
        num_steps: 10
        sigma_max: 10
        sigma_min: 0.01
        sigma_final: 0
        rho: 7
"""

import json
import os

import numpy as np
import torch

from .base import PDESolver
from .daps import Scheduler, build_surrogate
from .scheduler import resolve_schedule


class PDESolverFunBCS(PDESolver):
    def __init__(self, config):
        super().__init__(config)
        if (config.get("task", "inverse") or "inverse").lower() != "inverse":
            raise ValueError("FunBCS solves the inverse problem (task: inverse)")

        guidance = config["guidance"]
        self.annealing_config = guidance["annealing"].to_dict()
        self.num_steps = self.annealing_config["num_steps"]  # N
        self.save_indices = np.linspace(0, self.num_steps - 1, self.n_process_steps, dtype=int)

        cfg = guidance["funbcs"].to_dict()
        self.inner_steps = int(cfg["num_steps"])  # K
        self.lr = float(cfg["lr"])
        weights = cfg.get("weights", [0.0, 1.0])
        self.obs_weights = torch.tensor(weights, dtype=torch.float32, device=self.device).view(1, -1)

        self.surrogate = build_surrogate(config, self.device)

        sigmas = [float(s) for s in Scheduler(**self.annealing_config).sigma_steps[:-1]]
        schedule = cfg.get("schedule", None)
        if schedule is None:
            self.k_per_level = [self.inner_steps] * len(sigmas)
        else:
            self.k_per_level = resolve_schedule(schedule, sigmas, self.inner_steps)
        self._batch_idx = 0
        print(f"FunBCS: N={len(sigmas)} noise levels, lr={self.lr}, observation weights={weights}")
        print("FunBCS: optimization steps per noise level: "
              + "  ".join(f"{s:.4g}->{k}" for s, k in zip(sigmas, self.k_per_level))
              + f"  (total M = {sum(self.k_per_level)})")

    def load_data(self):
        super().load_data()
        self.normalizer = self.dataset.create_normalizer()

    def load_network(self):
        super().load_network()
        # Gradients are taken with respect to the denoiser input only.
        self.net.eval()
        self.net.requires_grad_(False)

    def _observation_loss(self, x0, observations):
        """Weighted observation loss [B] of the normalized coefficient estimate x0 [B, 1, H, W]."""
        u = self.surrogate(x0)  # solution field predicted by the neural operator
        x = self.normalizer.denormalize(torch.cat([x0, u], dim=1))
        loss = torch.cat([obs.get_observation_loss(x) for obs in observations], dim=1)  # [B, channels]
        return (loss * self.obs_weights).sum(dim=1)

    def _funbcs_step(self, xt, observations, sigma, sigma_next, n_steps):
        """One noise level: input-space optimization (lines 3-8 of Algorithm 1), then re-noising (line 9)."""
        sigma_t = torch.tensor(sigma, dtype=torch.float32, device=xt.device)
        v = xt.detach().clone().requires_grad_(True)  # warm start at the current noisy state
        optimizer = torch.optim.Adam([v], lr=self.lr)
        stats = {"sigma": sigma, "steps": int(n_steps)}
        for k in range(n_steps):
            optimizer.zero_grad(set_to_none=True)
            x0 = self.net(v, sigma_t).to(torch.float32)  # denoiser output (D)
            loss = self._observation_loss(x0, observations)  # measurement consistency (M)
            if k == 0:
                stats["obs_loss_first"] = float(loss.mean().detach())
            if k == n_steps - 1:
                stats["obs_loss_last"] = float(loss.mean().detach())
            loss.sum().backward()
            optimizer.step()

        with torch.no_grad():
            x0_hat = self.net(v.detach(), sigma_t).to(torch.float32)
            noise = self.noise_sampler.sample(self.batch_size).to(x0_hat.dtype) * sigma_next
            xt_next = x0_hat + noise
        return xt_next, x0_hat, stats

    def generate_single_batch(self, observations):
        scheduler = Scheduler(**self.annealing_config)
        sigmas = [float(s) for s in scheduler.sigma_steps]  # N noise levels, then sigma_final = 0
        xt = self.generate_latents().to(torch.float32) * scheduler.sigma_max

        intermediates, channel_index, diagnostics = [], None, []
        for step in range(self.num_steps):
            xt, x0_hat, stats = self._funbcs_step(xt, observations, sigmas[step], sigmas[step + 1],
                                                  self.k_per_level[step])
            diagnostics.append(stats)

            if step in self.save_indices:
                denorm_x0 = self.normalizer.denormalize(x0_hat, channel=0)
                denorm_xt = self.normalizer.denormalize(xt, channel=0)
                intermediates.append(torch.cat([denorm_x0, denorm_xt], dim=1))
                channel_index = list(range(denorm_x0.shape[1])) + list(range(denorm_xt.shape[1]))

            if xt.isnan().any():
                print(f"FunBCS step {step}: NaN detected!")
                break

        # sigma_final = 0, so xt is the denoised estimate of the last noise level.
        x_final = xt.detach()
        u = self.surrogate(x_final)
        pred = self.normalizer.transform(torch.cat([x_final, u], dim=1), denormalize=True)

        self._save_diagnostics(diagnostics)
        return pred, {"intermediates": intermediates, "intermediates_channel_index": channel_index}

    def _save_diagnostics(self, diagnostics):
        """Per noise level: sigma, optimization steps taken, observation loss at the first and last step."""
        os.makedirs(self.save_dir, exist_ok=True)
        with open(os.path.join(self.save_dir, f"funbcs_diagnostics_batch{self._batch_idx}.json"), "wt") as f:
            json.dump(diagnostics, f, indent=1)
        first = next((d["obs_loss_first"] for d in diagnostics if "obs_loss_first" in d), float("nan"))
        last = next((d["obs_loss_last"] for d in reversed(diagnostics) if "obs_loss_last" in d), float("nan"))
        print(f"FunBCS batch {self._batch_idx}: {sum(d['steps'] for d in diagnostics)} optimization steps, "
              f"observation loss {first:.4g} -> {last:.4g}")
        self._batch_idx += 1
