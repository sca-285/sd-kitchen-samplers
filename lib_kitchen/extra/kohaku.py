# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md

"""Kohaku LoNyu Yog, and Kohaku LoNyu Yog+ with its parts made adjustable.

Kohaku LoNyu Yog is the sampler of that name in Forge Classic (Neo) and reForge
(modules_forge/packages/k_diffusion/sampling.py, modules_forge/samplers_extra.py).
Each step of the first half of the schedule makes three model calls: at x, at -x,
and at a point stepped with the mean of those two slopes. It then steps to
sigma_down with the mean of the first and third slopes and adds ancestral noise.
The second half is one plain Euler step to sigma_down per step, with no noise
added back. "Kohaku LoNyu Yog" here is that code, for Forge, which lacks it.

Kohaku LoNyu Yog+ is the same sampler. With its settings at their defaults it gives
the same image. Each setting changes one part:

- split:        where the three-call half ends (original 0.5 of the steps)
- late noise:   add the ancestral noise in the second half too (original: no)
- Heun fix:     evaluate the third call at sigma_down, where its point is (original: at sigma)
- flow noise:   on flow models use the rectified-flow ancestral step (original: SD's formula)
- eta, s_noise: ancestral noise amount (original 1, 1)
"""

from __future__ import annotations

import math

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host
from lib_kitchen.canon.common import default_noise_sampler, get_ancestral_step, to_d


def heavy_steps(steps: int, split: float = 0.5) -> int:
    """Steps that make three model calls: i <= split * steps, as the original's i <= (len(sigmas)-1)/2."""
    return min(steps, int(math.floor(split * steps + 1e-9)) + 1)


def _run(model, x, sigmas, extra_args, callback, disable, s_churn, s_tmin, s_tmax, s_noise, noise_sampler, eta,
         split=0.5, late_noise=False, heun_fix=False, flow_noise=False):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    flow = flow_noise and _host.is_flow_model(model)
    n = len(sigmas) - 1
    for i in trange(n, disable=disable):
        gamma = min(s_churn / n, 2 ** 0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.
        eps = _host.randn_like(x) * s_noise
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            x = x + eps * (sigma_hat ** 2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)
        d = to_d(x, sigma_hat, denoised)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})

        if flow and sigmas[i + 1] == 0:
            x = denoised
            continue
        if flow:
            # Neo's Euler a RF step: sigma_down, then rescale and renoise to sigma_next.
            sigma_next = sigmas[i + 1]
            sigma_down = sigma_next * (1 + (sigma_next / sigmas[i] - 1) * eta)
            alpha_next, alpha_down = 1 - sigma_next, 1 - sigma_down
            sigma_up = (sigma_next ** 2 - sigma_down ** 2 * alpha_next ** 2 / alpha_down ** 2).clamp(min=0) ** 0.5
            rescale = alpha_next / alpha_down
        else:
            sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)
            rescale = 1.0
        dt = sigma_down - sigmas[i]

        if i <= split * n:
            x2 = -x
            denoised2 = model(x2, sigma_hat * s_in, **extra_args)
            d2 = to_d(x2, sigma_hat, denoised2)
            x3 = x + ((d + d2) / 2) * dt
            sigma3 = sigma_down if heun_fix else sigma_hat
            if heun_fix and float(sigma3) == 0:
                d3 = d
            else:
                denoised3 = model(x3, sigma3 * s_in, **extra_args)
                d3 = to_d(x3, sigma3, denoised3)
            x = x + ((d + d3) / 2) * dt
            add_noise = True
        else:
            x = x + d * dt
            add_noise = late_noise
        x = x * rescale
        if add_noise:
            # Always draw, even when sigma_up is 0: the seeded generator must advance as in the original.
            x = x + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up
    return x


@torch.no_grad()
def sample_kohaku_lonyu_yog(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=None,
                            s_tmin=None, s_tmax=float("inf"), s_noise=None, noise_sampler=None, eta=None):
    """Kohaku LoNyu Yog, as in Neo and reForge."""
    return _run(model, x, sigmas, extra_args, callback, disable,
                0.0 if s_churn is None else s_churn, 0.0 if s_tmin is None else s_tmin, s_tmax,
                1.0 if s_noise is None else s_noise, noise_sampler, 1.0 if eta is None else eta)


@torch.no_grad()
def sample_kohaku_lonyu_yog_plus(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
    """Kohaku LoNyu Yog with adjustable split, late noise, Heun fix and flow noise (Settings -> Kitchen Samplers)."""
    return _run(model, x, sigmas, extra_args, callback, disable,
                0.0, 0.0, float("inf"),
                float(_host.opt("kohaku_plus_s_noise", 1.0)), noise_sampler,
                float(_host.opt("kohaku_plus_eta", 1.0)),
                split=float(_host.opt("kohaku_plus_split", 0.5)),
                late_noise=_host.opt("kohaku_plus_late_noise", "Off (original)") == "On",
                heun_fix=_host.opt("kohaku_plus_heun_fix", "Off (original)") == "On",
                flow_noise=_host.opt("kohaku_plus_flow_noise", "Off (original)") == "On")
