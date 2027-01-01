# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md

"""Forward-Value sampler (first order, one model call per step).

From "Are First-Order Diffusion Samplers Really Slower? A Fast Forward-Value
Approach" (arXiv 2512.24927). Each step is a DDIM step whose data prediction is
taken at a look-ahead of the point it lands on, instead of at the point it
leaves:

    x_hat  = DDIM(x_prev, mu_prev, s -> t)      look-ahead, from the last prediction
    mu     = D(x_hat, t)                        the step's one model call
    x      = DDIM(x_prev, mu, s -> t)

with DDIM(x, mu, s -> t) = (sigma_t / sigma_s) x - (sigma_t alpha_s / sigma_s - alpha_t) mu
for x = alpha x0 + sigma noise (alpha = 1 on SD / SDXL, 1 - sigma on flow models).
The first prediction is made at the starting latent, so n steps cost n model calls.
The last step, to sigma 0, returns the look-ahead, which is DDIM with the last prediction.
The paper reports its gains at 4 to 8 steps; past about 10 the higher-order solvers catch up.
"""

from __future__ import annotations

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host


def _ddim(x, mu, sigma, sigma_next, alpha, alpha_next):
    return (sigma_next / sigma) * x - (sigma_next * alpha / sigma - alpha_next) * mu


@torch.no_grad()
def sample_forward_value(model, x, sigmas, extra_args=None, callback=None, disable=None):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    flow = _host.is_flow_model(model)

    def alpha(sig):
        return 1 - sig if flow else torch.ones_like(sig)

    mu = model(x, sigmas[0] * s_in, **extra_args)
    for i in trange(len(sigmas) - 1, disable=disable):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": mu})
        if sigma_next == 0:
            x = mu
            break
        a, a_next = alpha(sigma), alpha(sigma_next)
        x_hat = _ddim(x, mu, sigma, sigma_next, a, a_next)
        mu = model(x_hat, sigma_next * s_in, **extra_args)
        x = _ddim(x, mu, sigma, sigma_next, a, a_next)
    return x
