# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md

"""DEIS 2M / 3M / 4M as RES4LYF runs them.

RES4LYF's deis_2m/3m/4m are fixed-order DEIS with the "rhoab" coefficients
(Adams-Bashforth on the derivative in sigma), started with Ralston 2s/3s/4s
while the history is still short. The WebUI DEIS (canon/from_reforge.sample_deis)
uses the "tab" coefficients, which integrate SD's variance-preserving beta schedule,
and starts with a plain Euler step. rhoab works in sigma alone, so it is the same
method on SD and flow models.

Step i < order runs a Ralston step of that order (order model calls); after that
each step is one model call. The last step, to sigma 0, returns the denoised image.
"""

from __future__ import annotations

import torch
from tqdm.auto import trange

import numpy as np

# Butcher tableaux (a, b, c) of Ralston's minimum-error methods.
_S5 = 5 ** 0.5
RALSTON = {
    2: ([[], [2 / 3]], [1 / 4, 3 / 4], [0, 2 / 3]),
    3: ([[], [1 / 2], [0, 3 / 4]], [2 / 9, 1 / 3, 4 / 9], [0, 1 / 2, 3 / 4]),
    4: ([[], [2 / 5],
         [(-2889 + 1428 * _S5) / 1024, (3785 - 1620 * _S5) / 1024],
         [(-3365 + 2094 * _S5) / 6040, (-975 - 3046 * _S5) / 2552, (467040 + 203968 * _S5) / 240845]],
        [(263 + 24 * _S5) / 1812, (125 - 1000 * _S5) / 3828, (3426304 + 1661952 * _S5) / 5924787,
         (30 - 4 * _S5) / 123],
        [0, 2 / 5, (14 - 3 * _S5) / 16, 1]),
}


def startup_calls(order: int) -> int:
    """Model calls beyond one per step: `order` Ralston steps of `order` calls each."""
    return order * (order - 1)


def rhoab_coefficients(sigmas, i, order):
    """DEIS "rhoab" weights for the step sigmas[i] -> sigmas[i+1]: [current, previous, ...].

    Adams-Bashforth in sigma: the integral over the step of each Lagrange basis
    polynomial through sigmas[i], sigmas[i-1], ..., sigmas[i-order+1]. This is
    RES4LYF's deis_coefficients for max_order = order (the copy in the WebUIs
    offsets the order by one, which is why their DEIS only offers "tab").
    """
    t = [float(sigmas[i - k]) for k in range(order)]
    start, end = float(sigmas[i]), float(sigmas[i + 1])
    weights = []
    for j in range(order):
        basis = np.poly1d([1.0])
        for m in range(order):
            if m != j:
                basis *= np.poly1d([1.0, -t[m]]) / (t[j] - t[m])
        integral = basis.integ()
        weights.append(integral(end) - integral(start))
    return weights


def _derivative(model, x, sigma, s_in, extra_args):
    denoised = model(x, sigma * s_in, **extra_args)
    return (x - denoised) / sigma, denoised


def _make(order: int):
    @torch.no_grad()
    def sampler(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        a, b, c = RALSTON[order]
        history = []                     # derivatives at the start of past steps, newest last
        for i in trange(len(sigmas) - 1, disable=disable):
            sigma, sigma_next = sigmas[i], sigmas[i + 1]
            d, denoised = _derivative(model, x, sigma, s_in, extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
            if sigma_next == 0:
                x = denoised
            elif i < order:
                # Ralston start-up: explicit RK on dx/dsigma = d.
                h = sigma_next - sigma
                k = [d]
                for j in range(1, len(c)):
                    xj = x + h * sum(a[j][m] * k[m] for m in range(j))
                    k.append(_derivative(model, xj, sigma + c[j] * h, s_in, extra_args)[0])
                x = x + h * sum(bj * kj for bj, kj in zip(b, k))
            else:
                weights = rhoab_coefficients(sigmas, i, order)      # [current, previous, ...]
                x = x + weights[0] * d + sum(w * history[-1 - m] for m, w in enumerate(weights[1:]))
            history = (history + [d])[-(order - 1):]
        return x

    sampler.__name__ = f"sample_deis_{order}m"
    sampler.__doc__ = f"DEIS {order}M (rhoab coefficients, Ralston {order}s start-up), as in RES4LYF."
    return sampler


sample_deis_2m = _make(2)
sample_deis_3m = _make(3)
sample_deis_4m = _make(4)
