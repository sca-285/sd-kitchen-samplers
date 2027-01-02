# Notes

Measurements taken while building Kitchen Samplers, and the reasons for the main choices. Numbers were measured against:

- Forge (lllyasviel) at `dfdcbab`
- reForge at `739b2e1`
- Forge Classic (Neo) at `76586f6`

## 1. One entry per algorithm

A sampler is only left out when it was **measured** to be the same algorithm as one the WebUI already ships. A matching name alone is not enough.

| Entry here | Is the same as | Measured |
|---|---|---|
| every `lib_kitchen/canon` copy | the reForge / Neo original it was generated from | max diff 0.0 (Neo's Euler CFG++ 2e-6); SD and flow |
| RES4LYF res_2m ODE | Res Multistep | 2e-6 SD, 7e-7 flow |
| RES4LYF res_2s_stable ODE | EXP Heun 2 x0 (reForge) | 6e-7 on SD; see below for flow |
| Extra Samplers' Euler Dy / SMEA Dy / Negative / Dy Negative | reForge's `sd_samplers_kdiffusion_smea` | identical code |
| Extra Samplers' Gradient Estimation, Res Multistep ×4 | the ComfyUI versions shipped by reForge / Neo | copies of the same ComfyUI source (compared by reading, not re-measured) |

**EXP Heun 2 x0 on flow models.** On flow models reForge's version steps in the model's own log-SNR, and RES4LYF's steps in −log σ. Both are second-order and equally accurate: the error against a converged solution is 6.04e-2 here and 5.86e-2 for reForge's. They differ by at most 7e-3, so a PNG from reForge reproduces closely here, but not bit for bit.

**Not merged: RES4LYF res_2m and Res Multistep Ancestral.** Without noise they are identical. Given the same noise they differ by up to 3.0, because they carry the multistep history differently once noise is added. So `RES4LYF res_2m` stays an entry of its own.

Names are compared case- and punctuation-insensitively, so "SA-Solver" matches "SA Solver". That avoids registering a second copy of a sampler reForge already lists under different spelling in `forge_alter_samplers`.

## 2. Differences between the WebUIs

`lib_kitchen/host.py` holds everything that differs between the WebUIs.

- **Model sampling.** reForge exposes it through `model_patcher.get_model_object("model_sampling")`, with flow models detected by the CONST class. Forge and Neo use `inner_model.predictor`, with `prediction_type == "const"`.
- **Seeded noise.** Each WebUI installs its `TorchHijack` on its own k-diffusion module. The copies here draw noise through that hijack. Same seed gives the same image on all three.
- **reForge with the ComfyUI backend (Gradio 6, Dec 2026).** reForge now vendors ComfyUI as `comfy/` and keeps `ldm_patched` only as a deprecated import alias. Its `TorchHijack` goes on `comfy.k_diffusion.sampling` and `k_diff.k_diffusion.sampling`, so the noise lookup checks those first; without them the ancestral and SDE samplers here drew unseeded noise. reForge is recognised by `comfy.k_diffusion` (Neo's `comfy` package has no `k_diffusion`) before `ldm_patched` is tried, so the new reForge never logs the alias warning. SD 1.x, SD 2 and SDXL sample on reForge's A1111 route and get every sampler here. The other families (Flux, Anima, ...) sample on reForge's native route, which only offers ComfyUI's own samplers, so the samplers here are not listed for them.
- **CFG++ hooks.** reForge and Neo pass `extra_args["model_options"]` down to the CFG function. Forge ignores it. On Forge, the post-CFG hook is added to the UNet's own `model_options` for the length of the call and then removed.
- **`model.last_noise_uncond`.** This exists in reForge and Forge but not in Neo. Extra Samplers' Euler Multipass CFG++ used it and failed on Neo. It now reads the uncond prediction from a post-CFG hook.
- **reForge's alter samplers** use a hard-coded scheduler table and do not go through the WebUI's scheduler list. See section 3.

## 3. Fixes

| What | Before | After | Test |
|---|---|---|---|
| reForge: its own samplers (DEIS, SEEDS, Gradient Estimation, …) with a schedule type they did not know | silently Normal | Beta 57, Linear Log, Bong Tangent, Linear Quadratic are used; reForge's own table untouched | `test_sampling_in_host` (reForge) |
| Sinusoidal SF, Invcosinusoidal SF, React Cosinusoidal DynSF | n sigmas, last one about 5e-9 to 2e-5 instead of 0; one step fewer than asked; DEIS and DDPM gave NaN | end on 0 | `test_sampling_in_host` |
| Align Your Steps 11 / 32 / GITS (copies here) | last entry an absolute 0.029 / 0.015; on flow models the schedule went 0.016 → 0.029 → 0 | same ratio of sigma_max as the other entries; unchanged on SD 1.x / SDXL | `test_sampling_in_host` |
| Heun Ancestral (Extra Samplers) | built its own Brownian noise from `extra_args["seed"]`, which no WebUI sets | uses the WebUI's seeded noise sampler | `test_sampling_in_host` |
| DDPM on flow models (Flux, Anima…) | reForge's VP formula (`alpha_cumprod = 1/(1+σ²)`) on flow sigmas: on a toy flow problem the output mean drifted to 1.27 / 1.40 / 1.47 at 10 / 20 / 30 FlowMatch steps instead of 1.00 | DDPM step for `x = (1-σ)·x0 + σ·noise`: mean 0.99 / 0.99 / 1.00; std approaches the data's as steps grow (0.46 at 100, 0.49 at 400). SD and SDXL still use reForge's code and are bit-identical | toy test (Dec 2026) |
| Euler Multipass CFG++ (Extra Samplers) | AttributeError on Neo | works on all three | `test_sampling_in_host` |
| SSPRK3 (Extra Samplers) | `sigmas` keyword-only: `func(model, x, sigmas)` raised TypeError. The WebUIs pass it by keyword, so they were not affected. | positional or keyword | `test_catalogue` |
| RES4LYF abnorsett_3m / 4m | 4 / 9 start-up model calls not counted | counted in total_steps | `test_catalogue`, `test_sampling_in_host` |
| Adaptive Progressive, Langevin Euler (Extra Samplers) | settings from an always-visible accordion | Settings → Kitchen Samplers; values in the infotext; old keys and PNG info still work | `test_in_host` |

At the same step count, a missing final 0 does not change image quality for Euler, DPM++ 2M, Heun or RES4LYF res_3s. It does break samplers that expect the schedule to end at 0. Without it, DEIS and DDPM produced NaN on SD and flow models alike.

## 4. Kept as the source has them

These are faithful copies. Their behaviour is the source's design, or at least not clearly a slip, so they were left alone.

- **Cosine-exponential Blend** does not decrease. With the default decay of 0.9 it dips to about 0.56·σmax, climbs back to 0.9·σmax, and then jumps to 0. For example, on SD at 8 steps: 14.6, 10.7, 8.7, 8.2, 8.8, 9.9, 11.5, 13.2, 0.
- **Karras Dynamic** starts above σmax: 31.4 against 14.6 on SD. Its rho oscillates with the step, `cos(i·2π/n)·2 + rho`, and the first step uses rho + 2.
- **Laplace** on flow models repeats σ = 1.0 for the first few steps, clamped at σmax. Those steps spend model calls without moving.
- **Align Your Steps Custom** takes absolute sigmas and is meant for SD. On a flow model, enter a list that starts at 1.0.
- **DDPM with React Cosinusoidal DynSF** gives NaN. The penultimate sigma of about 2e-5 makes DDPM's alpha round to 1 in float32. reForge's own DDPM does the same with reForge's own React Cosinusoidal DynSF.
- WebUI schedules this extension does not touch:
  - **KL Optimal** ends at σmin rather than 0 (Forge, reForge and Neo).
  - Neo's and reForge's own **Align Your Steps** has the absolute-0.029 ending on flow models.

## 5. Flow models (Flux, SD3, Wan…)

Every sampler here runs on flow models on all three WebUIs. The tests check finite output, reproducible seeds and correct model-call counts. Accuracy against Euler at the same number of model calls (`test_catalogue.py`, 12 steps, CFG 3):

- **On SD models**, most of RES4LYF's 3- to 6-stage methods are 20–100× more accurate than Euler. A few are only 1–1.5× better: res_4s krogstad_alt, strehmel_weiner_alt, friedli, minchev, munthe-kaas, and res_5s hochbruck-ostermann. DEIS, IPNDM and IPNDM_V are 5–11× more accurate.
- **On flow models the gain mostly disappears.** With a flow schedule the final step (σ → 0, `x = denoised`) dominates the error. High-order methods come out roughly level with Euler: res_3s is 0.82× Euler's error, and res_6s is 1.67× (worse). The step to σ = 0 has to be a plain `x = denoised`: evaluating a final stage at σ ≈ 0 blew it up by about 1e3. On flow models, spend the model calls on more steps rather than more stages.
- The update rule `dx/dσ = (x − D)/σ` holds for rectified flow as well, so every VE-form integrator here is valid on flow models. No flow-specific adapter is needed.

## 6. Numbers per WebUI

| | Forge | reForge | Neo |
|---|---|---|---|
| samplers added / already present | 98 / 6 | 73 / 31 | 97 / 7 |
| schedule types added | 15 | 6 | 16 |
| settings added | 49 | 20 | 56 |
| `test_in_host` | 34 pass | 34 pass | 34 pass |
| `test_sampling_in_host` | 198 pass | 151 pass | 198 pass |

The test counts are from before the December 2026 and January 2027 additions (sections 7 and 8), which were checked separately.

reForge has fewer sampling checks because 28 of the entries are its own samplers, which are not re-tested.

## 7. Added in December 2026

Measured on a CPU toy problem (Gaussian data, where the exact ODE solution is known), not in a WebUI.

- **AB3** (ComfyUI): error against the exact solution falls from 0.33 to 0.10 to 0.020 at 6, 10 and 20 Karras steps on SD-style sigmas, so it behaves as a high-order method. The first step makes one extra model call, counted in total steps.
- **CFG++ UD10 AB** (ComfyUI `3ac5d79`, Aug 2026): with uncond equal to cond it solves the same ODE as Euler CFG++. On flow sigmas at 10 Optimal Steps it lands 0.029 from the exact solution, against 0.51 for Euler CFG++. On SD sigmas the two are close (0.24 and 0.25 at 10 steps). ComfyUI tuned it for base Anima at CFG 2.0, and nobody has published SDXL or Flux settings for it yet.
- **Optimal Steps** gives the 10-step FLUX table unchanged (last entry 0) and log-linear interpolation for other step counts, as ComfyUI does. Its tables are for flow models. On SD sigmas it falls back to Karras.
- On reForge, AB3 and CFG++ UD10 AB resolve to reForge's own entries. Optimal Steps is added on all three WebUIs. On reForge, Flux and the other native families list only ComfyUI's own schedule types, so it shows there for SD 1.x, SD 2 and SDXL only, where it falls back to Karras. Use it with Flux on Forge or Neo.
- **Flow Shift**: with shift 0 it reads s from the model's sigma table at t = 1/2 (s = σ/(1−σ)). On a Flux table (mu 1.15) that gives 3.158, and the schedule matches Neo's Simple to 6e-8; on an SD3-style table (shift 3) it gives 3.0 and matches exactly. For Flux, the exponential shift with mu equals the linear shift with s = e^mu, so one formula covers both. Neo's FlowMatchEulerDiscrete passes Flux's 1.15 to diffusers as a linear shift: at 8 steps it gives 1.0, 0.89, 0.78, 0.66, 0.54, 0.41, 0.28, 0.14 against Flux's own 1.0, 0.96, 0.91, 0.84, 0.76, 0.66, 0.51, 0.31.

## 8. Added in January 2027

Same CPU toy problem as section 7 (Gaussian data, exact ODE solution known). Error against the exact solution / model calls, at 6, 10 and 20 steps:

| | SD sigmas (Karras) | flow sigmas (FlowMatch, shift 3) |
|---|---|---|
| WebUI DEIS (tab, order 3) | 0.240/6, 0.078/10, 0.015/20 | 0.677/6, 0.317/10, 0.079/20 |
| DEIS 2M | 0.410/8, 0.182/12, 0.054/22 | 0.705/8, 0.362/12, 0.108/22 |
| DEIS 3M | 0.310/12, 0.135/16, 0.027/26 | 0.682/12, 0.323/16, 0.081/26 |
| DEIS 4M | 0.000/18, 0.108/22, 0.017/32 | 0.672/18, 0.309/22, 0.080/32 |
| Forward-Value | 0.366/6, **0.038/10**, 0.081/20 | 0.733/6, 0.402/10, 0.120/20 |

- DEIS 2M/3M/4M: the rhoab weights match the Adams-Bashforth integral in sigma (checked against ComfyUI's `linear_multistep_coeff`). The WebUI copy of DEIS offsets the rhoab order by one, so its `deis_mode` stays on "tab". Model calls match total steps exactly.
- Forward-Value makes exactly one model call per step. It was best of these at 10 SD steps and falls behind at 20, as the paper says for higher step counts.
- Euler a Colored: with strength 0 it equals the flow DDPM step exactly. The colouring keeps the variance of white noise (1.014 → 1.010). The toy has white data, so it cannot show the effect on detail; that needs real images.
- Kohaku LoNyu Yog and Yog+ at defaults are `torch.equal` to Neo's code on SD and flow sigmas at 9, 10 and 20 steps, including the seeded noise draws, and total steps count every model call (19, 22, 42). On flow sigmas the original drifts the mean to 1.40 (target 1.00). Flow noise alone fixes the mean (1.000) but leaves the spread too small (std 0.12, target 0.50); flow noise with late noise gives mean 1.000, std 0.39, close to Euler a.

### Ports from ComfyUI custom nodes (January 2027)

Checked against the original code, run on the same toy problem:

- DDRK HC2 / HC3 / HC3+ / Arc give the same latents as DDRK Omega 1.13.0's `hc2_step` / `arc_step` (largest difference 0.0) on SD and flow sigmas at 6, 10 and 20 steps, with the same model calls (HC3+ one extra). The DDRK Arc schedule is `torch.equal` to DDRK's `arc_sigmas`.
- Error against the exact solution / calls, SD (Karras) at 6, 10, 20 steps: HC2 0.008/6, 0.121/10, 0.038/20; HC3 0.048/6, 0.040/10, 0.004/20; HC3+ 0.010/7, 0.052/11, 0.007/21. Flow (shift 3): HC2 0.705, 0.328, 0.073; HC3 0.712, 0.334, 0.069. Arc is exact on this toy (Gaussian data, where the prediction is linear in Arc's variable), so the toy cannot rank it.
- Euler Accelerator is `torch.equal` to the node's sampler for all three second samplers and orders 1M–3M, SD and flow, with the same noise draws.
