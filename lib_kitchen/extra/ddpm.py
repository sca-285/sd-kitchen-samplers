# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md

"""DDPM that also works on flow models.

The DDPM that reForge and ComfyUI ship (lib_kitchen/canon, sample_ddpm) converts the
k-diffusion sigma to a variance-preserving alpha_cumprod = 1 / (1 + sigma^2). That is
right for SD 1.x / SDXL, where x = x0 + sigma * noise, but on a flow model
(x = (1 - sigma) * x0 + sigma * noise: Flux, Anima, Z-Image...) every step aims at
the wrong noise level and the colours blow out.

The ancestral DDPM step written for x = alpha * x0 + sigma * noise:

    noise_hat = (x - alpha * x0_hat) / sigma
    keep      = (alpha * sigma_next) / (alpha_next * sigma)      (clamped to 1)
    x_next    = alpha_next * x0_hat + sigma_next * (keep * noise_hat + sqrt(1 - keep^2) * z)

keep^2 is 1 minus the share of sigma_next^2 that the DDPM posterior draws fresh. With
alpha = 1 this is the usual DDPM (which then equals Euler a at eta 1). On SD / SDXL the
reForge code is still used, so those images are bit for bit the same as before.
"""

from __future__ import annotations

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host
from lib_kitchen.canon import from_reforge as _reforge
from lib_kitchen.canon.common import default_noise_sampler


@torch.no_grad()
def sample_ddpm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
    if not _host.is_flow_model(model):
        return _reforge.sample_ddpm(model, x, sigmas, extra_args=extra_args, callback=callback,
                                    disable=disable, noise_sampler=noise_sampler)

    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x, seed=extra_args.get("seed", None)) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        if sigma_next == 0:
            x = denoised
            continue

        alpha, alpha_next = 1 - sigma, 1 - sigma_next
        noise_hat = (x - alpha * denoised) / sigma
        keep = ((alpha * sigma_next) / (alpha_next * sigma)).clamp(max=1.0)
        fresh = noise_sampler(sigma, sigma_next)
        x = alpha_next * denoised + sigma_next * (keep * noise_hat + (1 - keep ** 2).sqrt() * fresh)
    return x
