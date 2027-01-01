# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md

"""Euler a with coloured noise.

Idea from "Colored Noise Diffusion Sampling" (arXiv 2605.30332): an ancestral /
SDE sampler injects white noise, the same energy at every spatial frequency,
although coarse frequencies settle early and fine ones late. Coloured noise puts
more of the injected energy into the bands that are still unresolved, and keeps
the average variance of white noise.

The paper fits a table per model from ODE trajectories. This version needs no
table: it estimates each band's signal power from the step's own denoised
prediction and takes the posterior noise share of the band,

    u(f) = sigma^2 / (alpha^2 * P(f) + sigma^2),     scale(f) = sqrt(u(f)), mean(scale^2) = 1

per image and channel. So at high noise it is close to white, and as coarse bands
settle the fresh noise moves to the fine ones. The white noise comes from the
WebUI's seeded noise, so the same seed gives the same image.

The step is the ancestral step for x = alpha x0 + sigma noise (alpha = 1 on SD, where
it is Euler a, and 1 - sigma on flow models), with eta and s_noise from Settings.
"""

from __future__ import annotations

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host
from lib_kitchen.canon.common import default_noise_sampler


def _radial_bands(h, w, n_bands, device):
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    r = (fy ** 2 + fx ** 2).sqrt() / (0.5 * 2 ** 0.5)          # 0 (DC) .. 1 (corner)
    return (r * n_bands).long().clamp(max=n_bands - 1)         # symmetric: keeps the inverse FFT real


def colour(noise, denoised, sigma, alpha, n_bands=16, strength=1.0):
    """White `noise` re-weighted per radial band by how unresolved the band still is."""
    if noise.ndim != 4 or strength <= 0:
        return noise
    b, c, h, w = noise.shape
    band = _radial_bands(h, w, n_bands, noise.device)
    flat = band.flatten()

    spec = torch.fft.fft2(denoised.float(), norm="ortho")
    power = spec.abs() ** 2                                       # b, c, h, w
    count = torch.bincount(flat, minlength=n_bands).clamp(min=1).to(power.dtype)
    summed = torch.zeros(b, c, n_bands, device=noise.device, dtype=power.dtype).index_add_(2, flat, power.flatten(2))
    band_power = summed / count                                   # mean signal power per band
    s2 = float(sigma) ** 2
    share = s2 / ((float(alpha) ** 2) * band_power + s2)          # posterior noise share, 0..1
    scale = share.clamp(min=1e-4).sqrt()
    scale = scale ** strength
    per_bin = scale[:, :, band]                                   # b, c, h, w
    per_bin = per_bin / (per_bin ** 2).mean(dim=(-2, -1), keepdim=True).sqrt()
    coloured = torch.fft.ifft2(torch.fft.fft2(noise.float(), norm="ortho") * per_bin, norm="ortho").real
    return coloured.to(noise.dtype)


@torch.no_grad()
def sample_euler_a_colored(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
    eta = float(_host.opt("colored_noise_eta", 1.0))
    s_noise = float(_host.opt("colored_noise_s_noise", 1.0))
    strength = float(_host.opt("colored_noise_strength", 1.0))
    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x, seed=extra_args.get("seed", None)) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])
    flow = _host.is_flow_model(model)

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        if sigma_next == 0:
            x = denoised
            continue
        alpha = 1 - sigma if flow else torch.ones_like(sigma)
        alpha_next = 1 - sigma_next if flow else torch.ones_like(sigma_next)
        keep = ((alpha * sigma_next) / (alpha_next * sigma)).clamp(max=1.0)
        fresh_share = (1 - keep ** 2) * eta ** 2                  # eta 1: DDPM / Euler a; eta 0: DDIM
        keep = (1 - fresh_share).clamp(min=0.0).sqrt()
        noise_hat = (x - alpha * denoised) / sigma
        z = colour(noise_sampler(sigma, sigma_next), denoised, sigma_next, alpha_next, strength=strength)
        x = alpha_next * denoised + sigma_next * (keep * noise_hat + fresh_share.sqrt() * s_noise * z)
    return x
