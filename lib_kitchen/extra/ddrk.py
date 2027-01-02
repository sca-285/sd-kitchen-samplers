# SPDX-License-Identifier: AGPL-3.0-or-later
# Kitchen Samplers. Third-party code and licenses: NOTICE.md
#
# Ported from DDRK Omega Sampler 1.13.0 (ddrk_omega/sampler.py),
# Copyright (c) 2026 HVOSTOVSKY, MIT License: https://github.com/HVOSTOVSKY/DDRK-Omega-Sampler

"""DDRK Omega's one-call integrators: HC2, HC3 and Arc, plus its Arc schedule.

HC2 is a data-prediction multistep step in half-log-SNR (lambda = -log sigma on
SD / SDXL, log((1 - sigma) / sigma) on flow models), with the slope of the last
two predictions as its second-order term, capped per element at `kappa` times
the first-order step. HC3 is HC2 plus two things: a trust factor that scales the
extrapolation down where consecutive slopes disagree (high CFG at few steps),
and a zero-cost corrector that redoes the previous step by interpolation once
the model has been called at its end. Both make one model call per step. With
max order 3 (HC3+), the first step spends one extra call on a Heun bootstrap
and a third-order term is added where it converges.

Arc reintegrates the last interval and predicts the next one in a bounded
angular variable, also at one call per step; it pairs with the Arc schedule
(equal angular distance between steps).

The code follows DDRK's with its telemetry and the momentum / SABER / restart
machinery left out; those are off for HC2 / HC3 / Arc in DDRK too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from tqdm.auto import trange

from lib_kitchen import host as _host

_FLOW_SIGMA_CAP = 1.0 - 1e-4


def _safe_sigma(s) -> float:
    return max(float(s), 1e-8)


def _lambda(sigma, flow: bool) -> float:
    s = max(float(sigma), 1e-7)
    if flow:
        s = min(s, _FLOW_SIGMA_CAP)
        return math.log((1.0 - s) / s)
    return -math.log(s)


def _phi2(h: float) -> float:
    if abs(h) < 1e-3:
        return h * h / 2.0 - h ** 3 / 6.0 + h ** 4 / 24.0
    return (h - 1.0) + math.exp(-h)


def _phi3(h: float) -> float:
    if abs(h) < 1e-3:
        return h ** 3 / 6.0 - h ** 4 / 24.0 + h ** 5 / 120.0
    return (h * h / 2.0 - h + 1.0) - math.exp(-h)


@dataclass
class _ArcHistory:
    target: float
    du: float
    data: torch.Tensor
    slope: Optional[torch.Tensor]
    applied: Optional[torch.Tensor]
    linear: float
    quadratic: float


class _State:
    def __init__(self, flow: bool):
        self.flow = flow
        self.D_prev = self.D_prev2 = None
        self.lam_prev = self.lam_prev2 = None
        self.pc = None
        self.arc = None


# ----------------------------------------------------------------- HC2 / HC3

def _free_correction(pc, denoised, lam):
    """Redo the step that just ended by interpolating D instead of extrapolating it."""
    h = lam - pc["lam"]
    if abs(lam - pc["lam_next"]) > 1e-6 or abs(h) < 1e-8:
        return None
    alpha = pc["alpha_next"]
    r_a = (denoised - pc["D"]) / h
    corr = r_a * (alpha * _phi2(h))
    if pc["D2"] is not None:
        h_b = pc["lam"] - pc["lam2"]
        if abs(h_b) > 1e-8:
            r_b = (pc["D"] - pc["D2"]) / h_b
            dd = (r_a - r_b) / (h + h_b)
            corr = corr + dd * (alpha * (2.0 * _phi3(h) - h * _phi2(h)))
    applied = pc["applied"]
    return corr - applied if applied is not None else corr


def _trust(r, state: _State):
    """theta = 1 - |r - r_prev| / (|r| + |r_prev|) per image: ~1 on a smooth path, ~0 when slopes turn."""
    if state.D_prev is None or state.D_prev2 is None or state.lam_prev is None or state.lam_prev2 is None:
        return None
    h_b = state.lam_prev - state.lam_prev2
    if abs(h_b) < 1e-8:
        return None
    r_prev = (state.D_prev - state.D_prev2) / h_b
    dims = tuple(range(1, r.dim()))
    n_r = torch.linalg.vector_norm(r, dim=dims, keepdim=True)
    n_p = torch.linalg.vector_norm(r_prev, dim=dims, keepdim=True)
    n_d = torch.linalg.vector_norm(r - r_prev, dim=dims, keepdim=True)
    return (1.0 - n_d / (n_r + n_p).clamp_min(1e-12)).clamp(0.0, 1.0)


def _hc2_step(x, sigma, sigma_next, model_fn, state: _State, kappa=1.0, max_order=2,
              free_corrector=False, damping=False):
    s = _safe_sigma(sigma)
    sigma_next_f = float(sigma_next)
    flow = state.flow

    denoised = model_fn(x, sigma)
    lam = _lambda(s, flow)

    pc, state.pc = state.pc, None
    if free_corrector and pc is not None and sigma_next_f > 1e-7:
        delta = _free_correction(pc, denoised, lam)
        if delta is not None:
            x = x + delta

    if sigma_next_f <= 1e-7:
        state.D_prev2, state.lam_prev2 = state.D_prev, state.lam_prev
        state.D_prev, state.lam_prev = denoised, lam
        return denoised, denoised

    h = _lambda(sigma_next_f, flow) - lam
    exp_neg_h = math.exp(-h)
    alpha_next = (1.0 - sigma_next_f) if flow else 1.0
    first_order = ((1.0 - sigma_next_f / s) if flow else (1.0 - exp_neg_h)) * (denoised - x)
    x_next = x + first_order
    applied = None
    bootstrapped = False

    has_1 = state.D_prev is not None and state.lam_prev is not None
    h_prev = (lam - state.lam_prev) if has_1 else 0.0

    if max_order >= 3 and not has_1:
        # Heun start-up: one extra model call so the run does not begin first order.
        denoised_2 = model_fn(x_next, sigma_next)
        d1 = (x - denoised) / s
        d2 = (x_next - denoised_2) / _safe_sigma(sigma_next)
        x_next = x + (d1 + d2) * 0.5 * (float(sigma_next) - float(sigma))
        bootstrapped = True
    elif has_1 and abs(h_prev) > 1e-8:
        r = (denoised - state.D_prev) / h_prev
        r_raw = r
        theta = None
        if damping:
            theta = _trust(r, state)
            if theta is not None:
                r = r * theta
        corr2 = r * (alpha_next * ((h - 1.0) + exp_neg_h))
        correction = corr2

        if max_order >= 3 and state.D_prev2 is not None and state.lam_prev2 is not None:
            h_prev2 = state.lam_prev - state.lam_prev2
            if abs(h_prev2) > 1e-8:
                d_prev = (state.D_prev - state.D_prev2) / h_prev2
                dd = (r_raw - d_prev) / (h_prev + h_prev2)
                if theta is not None:
                    dd = dd * (theta * theta)
                corr3 = dd * (alpha_next * ((h * h - 2.0 * h + 2.0) - 2.0 * exp_neg_h
                                            + h_prev * ((h - 1.0) + exp_neg_h)))
                n2 = float(corr2.abs().mean())
                if float(corr3.abs().mean()) < max(n2, 1e-12):
                    correction = corr2 + torch.clamp(corr3, -corr2.abs(), corr2.abs())

        bound = kappa * first_order.abs()
        limited = torch.clamp(correction, -bound, bound)
        x_next = x_next + limited
        applied = limited

    if free_corrector and not bootstrapped:
        state.pc = {"lam": lam, "lam_next": lam + h, "alpha_next": alpha_next, "D": denoised,
                    "applied": applied, "D2": state.D_prev if has_1 else None,
                    "lam2": state.lam_prev if has_1 else None}

    state.D_prev2, state.lam_prev2 = state.D_prev, state.lam_prev
    state.D_prev, state.lam_prev = denoised, lam
    return x_next, denoised


# ----------------------------------------------------------------------- Arc

def _arc_step(x, sigma, sigma_next, model_fn, state: _State):
    s, t = float(sigma), float(sigma_next)
    data = model_fn(x, sigma)
    prev, state.arc = state.arc, None
    if t == s:
        return x, data
    if not 0 <= t < s:
        raise ValueError("DDRK Arc needs decreasing non-negative sigmas.")
    a, b = (.5 * (1 - s), .5 * (1 - t)) if state.flow else (.5, .5)
    r, q = math.hypot(a, s), math.hypot(b, t)
    u, v = a / r, b / q
    du = v - u
    w = 1 - t / s
    blend = q * s / (r * t + q * s)
    d = data if data.dtype == torch.float64 else data.float()
    y = x.to(d.dtype)
    slope = applied = None
    if prev is not None and prev.target == s:
        diff = d - prev.data
        slope = diff / prev.du
        if t > 0:
            correction = prev.linear * diff
            if prev.slope is not None:
                correction = correction + prev.quadratic * (slope - prev.slope)
            if prev.applied is not None:
                correction = correction - prev.applied
            y = y + correction
        applied = diff * (w * min(1., blend * du / prev.du))
        if prev.slope is not None:
            p = prev.slope
            trust = (2 * p * slope / (p.square() + slope.square()).clamp_min(1.e-12))
            applied = applied * trust.clamp(0., 1.)

    if t > 0 and du > 1.e-12:
        quadratic = 0.
        if slope is not None and du > 1.e-6:
            angle = math.atan2(b * s - a * t, a * b + s * t)
            mean2 = 1 - angle * s * t / (.5 * (s - t))
            moment = mean2 - (u + v) * (u + blend * du) + u * v
            moment = max(-.25 * du * du, min(0., moment))
            if -moment <= prev.du * (du + prev.du):
                quadratic = w * moment / (du + prev.du)
        state.arc = _ArcHistory(t, du, d.detach(), slope, applied, w * blend, quadratic)

    out = d if t == 0 else y * (t / s) + d * w
    if applied is not None:
        out = out + applied
    return out.to(x.dtype), data


def arc_sigmas(n, sigma_min, sigma_max, device="cpu"):
    """DDRK's Arc grid: equal RMS angular distance over log-uniform signal scales 1/8 to 2."""
    flow = sigma_max <= 1.000001
    sigma_min, sigma_max = float(sigma_min), float(sigma_max)
    if n == 1:
        return torch.tensor([sigma_max, 0.], dtype=torch.float32, device=device)
    high = math.atan2(sigma_max, 1 - sigma_max if flow else 1.)
    low = 0. if flow else math.atan(sigma_min)
    t = torch.linspace(low, high, 2049, dtype=torch.float64)
    a, b = t.cos().square(), t.sin().square()
    speed = ((a / 64 + b) * (4 * a + b)).rsqrt()
    mass = torch.cat((t.new_zeros(1), (speed[1:] + speed[:-1]).cumsum(0)))
    targets = torch.linspace(float(mass[-1]), 0., n + int(flow), dtype=t.dtype)[1:-1]
    i = torch.searchsorted(mass, targets).clamp(1, len(mass) - 1)
    frac = (targets - mass[i - 1]) / (mass[i] - mass[i - 1])
    angle = torch.lerp(t[i - 1], t[i], frac)
    mid = angle.sin() / (angle.cos() + angle.sin()) if flow else angle.tan()
    end = [0.] if flow else [sigma_min, 0.]
    sigmas = torch.cat((t.new_tensor([sigma_max]), mid, t.new_tensor(end))).float()
    return sigmas.to(device=device)


# ------------------------------------------------------------------ samplers

def _run(model, x, sigmas, extra_args, callback, disable, step):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    state = _State(_host.is_flow_model(model))
    holder = {}

    def model_fn(xx, sig):
        out = model(xx, sig * s_in, **extra_args)
        if "first" not in holder:
            holder["first"] = out
        return out

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        holder.clear()
        x_new, _ = step(x, sigma, sigma_next, model_fn, state)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": holder["first"]})
        x = x_new
    return x


@torch.no_grad()
def sample_ddrk_hc2(model, x, sigmas, extra_args=None, callback=None, disable=None):
    k = float(_host.opt("ddrk_limiter_kappa", 1.0))
    return _run(model, x, sigmas, extra_args, callback, disable,
                lambda *a: _hc2_step(*a, kappa=k, max_order=2))


@torch.no_grad()
def sample_ddrk_hc3(model, x, sigmas, extra_args=None, callback=None, disable=None):
    k = float(_host.opt("ddrk_limiter_kappa", 1.0))
    return _run(model, x, sigmas, extra_args, callback, disable,
                lambda *a: _hc2_step(*a, kappa=k, max_order=2, free_corrector=True, damping=True))


@torch.no_grad()
def sample_ddrk_hc3_plus(model, x, sigmas, extra_args=None, callback=None, disable=None):
    k = float(_host.opt("ddrk_limiter_kappa", 1.0))
    return _run(model, x, sigmas, extra_args, callback, disable,
                lambda *a: _hc2_step(*a, kappa=k, max_order=3, free_corrector=True, damping=True))


@torch.no_grad()
def sample_ddrk_arc(model, x, sigmas, extra_args=None, callback=None, disable=None):
    return _run(model, x, sigmas, extra_args, callback, disable, _arc_step)
