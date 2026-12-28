# SPDX-License-Identifier: GPL-3.0-or-later
# From comfyanonymous / ComfyUI, comfy/k_diffusion/sampling.py (commit 3ac5d79 and later).
# See NOTICE.md.

"""Samplers ComfyUI added in 2026 that Forge and Neo lack: AB3 and CFG++ UD10 AB.

reForge ships both (as alter samplers), so there they resolve to reForge's own entry.
Math is ComfyUI's. Host plumbing goes through lib_kitchen.host: the model's sampling
object, the post-CFG hook (Forge ignores extra_args["model_options"]), and @torch.no_grad.
"""

from __future__ import annotations

from functools import partial

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host
from lib_kitchen.canon.common import sigma_to_half_log_snr, to_d


def linear_multistep_coeff(order, t, i, j):
    """Weight of node i-j in the Adams-Bashforth step from t[i] to t[i+1] (ComfyUI / k-diffusion)."""
    if order - 1 > i:
        raise ValueError(f"Order {order} too high for step {i}")

    def fn(tau):
        prod = 1.
        for k in range(order):
            if j == k:
                continue
            prod *= (tau - t[i - k]) / (t[i - j] - t[i - k])
        return prod

    from scipy import integrate
    return integrate.quad(fn, t[i], t[i + 1], epsrel=1e-4)[0]


@torch.no_grad()
def sample_ab3(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Third-order Adams-Bashforth in sigma space with an explicit midpoint first step."""
    extra_args = {} if extra_args is None else extra_args
    times = sigmas.tolist()
    batch = x.new_ones(x.shape[0])
    history = []
    nodes = []
    for i in trange(len(times) - 1, desc="AB3 sampling", unit="step", disable=disable):
        t, end = times[i:i + 2]
        if t == end:
            continue
        denoised = model(x, batch * sigmas[i], **extra_args)
        d = to_d(x, sigmas[i], denoised)
        if callback is not None:
            callback(dict(x=x, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=denoised))
        history = [d, *history[:2]]
        nodes = [*nodes[-2:], t]
        if len(nodes) == 1:
            mid = (t + end) / 2
            x_mid = x + (mid - t) * d
            d_mid = (x_mid - model(x_mid, batch * mid, **extra_args)) / mid
            x = x + (end - t) * d_mid
        else:
            order = len(nodes)
            grid = nodes + [end]
            coeffs = [linear_multistep_coeff(order, grid, order - 1, j) for j in range(order)]
            x = x + sum(weight * d for weight, d in zip(coeffs, history))
    return x


@_host.scoped
@torch.no_grad()
def _sample_cfgpp_history(model, x, sigmas, extra_args=None, callback=None, disable=None, history_weight=0.5,
                          zero_weight=None, zero_order=1, uncond_history_weight=0.0):
    """CFG++ Euler with variable-step AB2 history and optional sigma-zero extrapolation."""
    extra_args = {} if extra_args is None else extra_args
    model_sampling = _host.model_sampling(model)
    lambda_fn = partial(sigma_to_half_log_snr, model_sampling=model_sampling)
    s_in = x.new_ones([x.shape[0]])
    sigmas_cpu = sigmas.detach().cpu().numpy()
    derivatives = []
    denoised_history = []
    old_uncond_d = None
    uncond_denoised = None

    def post_cfg_function(args):
        nonlocal uncond_denoised
        # ComfyUI: args["uncond"] is None when CFG 1 skipped the negative. Hosts differ in which
        # keys they fill, so fall back to the cond prediction whenever there is no uncond one.
        has_uncond = args.get("uncond", True) is not None and args.get("uncond_denoised") is not None
        uncond_denoised = args["uncond_denoised"] if has_uncond else args["cond_denoised"]
        return args["denoised"]

    extra_args = _host.with_post_cfg(model, extra_args, post_cfg_function)

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        alpha_s = sigmas[i] * lambda_fn(sigmas[i]).exp()
        alpha_t = sigmas[i + 1] * lambda_fn(sigmas[i + 1]).exp() if sigmas[i + 1] != 0 else sigmas[i + 1].new_ones([])
        current_uncond_d = to_d(x, sigmas[i], alpha_s * uncond_denoised)
        uncond_d = current_uncond_d
        dt = sigmas[i + 1] - sigmas[i]
        if i > 0 and uncond_history_weight:
            step_ratio = dt / (sigmas[i] - sigmas[i - 1])
            uncond_d = uncond_d + uncond_history_weight * step_ratio * (current_uncond_d - old_uncond_d)
        euler_step = alpha_t * denoised + sigmas[i + 1] * uncond_d - x
        d = euler_step / dt
        derivatives.append(d)
        if len(derivatives) > 2:
            derivatives.pop(0)

        if len(derivatives) == 1:
            step = euler_step
        else:
            coeffs = [linear_multistep_coeff(2, sigmas_cpu, i, j) for j in range(2)]
            history_step = sum(coeff * derivative for coeff, derivative in zip(coeffs, reversed(derivatives)))
            step = torch.lerp(euler_step, history_step, history_weight)
        x = x + step
        if sigmas[i + 1] == 0 and zero_weight is not None and denoised_history:
            if zero_order == 2 and len(denoised_history) > 1:
                sigma_0, sigma_1, sigma_2 = sigmas[i - 2], sigmas[i - 1], sigmas[i]
                weight_0 = sigma_1 * sigma_2 / ((sigma_0 - sigma_1) * (sigma_0 - sigma_2))
                weight_1 = sigma_0 * sigma_2 / ((sigma_1 - sigma_0) * (sigma_1 - sigma_2))
                weight_2 = sigma_0 * sigma_1 / ((sigma_2 - sigma_0) * (sigma_2 - sigma_1))
                zero_prediction = weight_0 * denoised_history[-2] + weight_1 * denoised_history[-1] + weight_2 * denoised
            else:
                denoised_slope = (denoised - denoised_history[-1]) / (sigmas[i] - sigmas[i - 1])
                zero_prediction = denoised - sigmas[i] * denoised_slope
            x = torch.lerp(x, zero_prediction, zero_weight)
        denoised_history.append(denoised)
        if len(denoised_history) > 2:
            denoised_history.pop(0)
        old_uncond_d = current_uncond_d
    return x


def sample_cfgpp_ud10_ab(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """ComfyUI's CFG++ UD10 AB. Tuned on base Anima at CFG 2.0."""
    return _sample_cfgpp_history(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
                                 history_weight=0.25, zero_weight=1.0, uncond_history_weight=0.1)
