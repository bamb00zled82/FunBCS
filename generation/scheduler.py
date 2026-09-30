"""The scheduling function: allocating a budget of optimization steps across noise levels.

Given the noise levels sigma_1 > ... > sigma_N of the sampler, the scheduler assigns every level an
effort weight through a smooth window whose only task-specific parameters are its two edges,

    omega(sigma) = [1 + (sigma / sigma_high)^beta]^-1 * [1 + (sigma_low / sigma)^beta]^-1,

and distributes a total budget of M optimization steps as

    F(t_k) = k_min + (M - N k_min) * omega_k / sum_j omega_j,

rounding every share down and giving the remaining steps, one each, to the levels with the largest
remainders, so that sum_k F(t_k) = M exactly. The two modes differ only in the budget:

    accuracy mode     M = N K
    efficiency mode   M = M* = N k_min + (K - k_min) * sum_j omega_j / (tau * max_j omega_j),  capped at N K,

where K is the number of steps per level of the uniform allocation. FunBCS allocates its Adam steps
with it (generation/funbcs.py) and DDIS its Langevin steps (generation/daps.py).

Config block (`guidance.funbcs.schedule` for FunBCS, `guidance.langevin.schedule` for DDIS):

    sigma_low: 0.335     lower edge of the selection window; 0 removes it
    sigma_high: 2.6      upper edge of the selection window; null removes it
    beta: 2.0            slope of the window edges
    k_min: 10            steps kept at every noise level
    budget: accuracy     "accuracy" (M = N K), "efficiency" (M = M*) or an integer M
    tau: 0.7             efficiency mode only
"""

import numpy as np


def _logistic(x):
    """1 / (1 + exp(x)), overflow-safe for large beta."""
    x = np.clip(np.asarray(x, dtype=np.float64), -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(x))


def effort_weights(sigmas, sigma_low=0.0, sigma_high=None, beta=2.0):
    """omega(sigma) on every noise level; 1 / (1 + (sigma / s)^beta) is evaluated as a logistic in log sigma."""
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if sigmas.ndim != 1 or sigmas.size == 0 or np.any(sigmas <= 0):
        raise ValueError("effort_weights needs a non-empty list of positive noise levels")
    beta = float(beta)
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    w = np.ones_like(sigmas)
    if sigma_high is not None:
        w = w * _logistic(beta * np.log(sigmas / float(sigma_high)))
    if sigma_low is not None and float(sigma_low) > 0:
        w = w * _logistic(beta * np.log(float(sigma_low) / sigmas))
    return w


def efficiency_budget(weights, k_min, k_ref, tau):
    """M*: the budget at which a level whose weight is a fraction tau of the peak receives exactly k_ref steps."""
    w = np.asarray(weights, dtype=np.float64)
    tau = float(tau)
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    n, wsum, wmax = int(w.size), float(w.sum()), float(w.max())
    return int(min(round(n * k_min + (k_ref - k_min) * wsum / (tau * wmax)), n * k_ref))


def allocate_steps(weights, k_min, budget):
    """F(t_k) for every level: the floor k_min plus a share of the rest proportional to the weight."""
    w = np.asarray(weights, dtype=np.float64)
    n, k_min, budget = int(w.size), int(k_min), int(budget)
    if k_min < 0 or budget < n * k_min:
        raise ValueError(f"need 0 <= k_min and budget >= N * k_min, got k_min={k_min}, budget={budget}, N={n}")
    if float(w.max()) < 1e-6:
        raise ValueError("the selection window does not cover any noise level")
    share = (budget - n * k_min) * w / float(w.sum())
    base = np.floor(share + 1e-9).astype(int)
    for i in np.argsort(-(share - base), kind="stable")[: budget - n * k_min - int(base.sum())]:
        base[i] += 1
    return [int(k_min + b) for b in base]


def resolve_schedule(cfg, sigmas, k_ref):
    """Config block + noise levels (without the final sigma = 0) + K of the uniform allocation -> steps per level."""
    sigma_high = cfg.get("sigma_high", None)
    w = effort_weights(sigmas, sigma_low=float(cfg.get("sigma_low", 0.0) or 0.0),
                       sigma_high=None if sigma_high is None else float(sigma_high),
                       beta=float(cfg.get("beta", 2.0)))
    k_min, k_ref = int(cfg["k_min"]), int(k_ref)
    budget = cfg.get("budget", "accuracy")
    if budget == "accuracy":
        budget = len(w) * k_ref
    elif budget == "efficiency":
        budget = efficiency_budget(w, k_min, k_ref, cfg["tau"])
    return allocate_steps(w, k_min, int(budget))
