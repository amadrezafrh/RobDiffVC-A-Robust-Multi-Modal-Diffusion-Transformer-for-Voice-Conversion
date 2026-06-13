from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from contextlib import nullcontext

@dataclass
class SampleOptions:
    steps: int = 64
    cfg_strength: float = 3.0
    solver: str = "euler"  # euler | midpoint | rk4 (basic support)
    sway_sampling: Optional[float] = None
    use_epss: bool = False
    # List of dicts: each may include keys drop_audio_cond, drop_units, drop_ecapa, cfg_strength
    unconditional_paths: Optional[list] = None
    # Optional per-step schedule overriding strengths for unconditional paths.
    # Shape: [steps, K] where K = len(unconditional_paths). If provided, the i-th
    # row is used at step i. If lengths mismatch, schedule is ignored.
    cfg_strength_schedule: Optional[list[list[float]]] = None


def _epss_timesteps(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if n == 32:
        dt = 1 / 64
    else:
        dt = 1 / 32
    table = {
        5:  [0, 2, 4, 8, 16, 32],
        6:  [0, 2, 4, 6, 8, 16, 32],
        7:  [0, 2, 4, 6, 8, 16, 24, 32],
        10: [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
        12: [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        24: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36],
        32: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64],
    }
    idx = table.get(n, None)
    if idx is None:
        return torch.linspace(0, 1, n + 1, device=device, dtype=dtype)
    return dt * torch.tensor(idx, device=device, dtype=dtype)


def _time_schedule(steps: int, device: torch.device, dtype: torch.dtype, use_epss: bool, sway_sampling: Optional[float]) -> torch.Tensor:
    t = _epss_timesteps(steps, device, dtype) if use_epss else torch.linspace(0, 1, steps + 1, device=device, dtype=dtype)
    if sway_sampling is not None:
        t = t + sway_sampling * (torch.cos(torch.pi / 2 * t) - 1 + t)
    return t


def _ode_step(f, x: torch.Tensor, t0: torch.Tensor, t1: torch.Tensor, method: str) -> torch.Tensor:
    dt = (t1 - t0).to(x.dtype)
    if method == "rk4":
        k1 = f(t0, x)
        k2 = f(t0 + 0.5 * dt, x + 0.5 * dt * k1)
        k3 = f(t0 + 0.5 * dt, x + 0.5 * dt * k2)
        k4 = f(t1, x + dt * k3)
        return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    if method in ("midpoint", "heun"):
        k1 = f(t0, x)
        k2 = f(t0 + 0.5 * dt, x + 0.5 * dt * k1)
        return x + dt * k2
    # default Euler
    return x + dt * f(t0, x)


def sample(
    acoustic_model,
    units_prompt: torch.Tensor,
    units_source: torch.Tensor,
    mel_prompt: torch.Tensor,   # (T_p, n_mels)
    mel_source: torch.Tensor,   # (T_s, n_mels)
    ecapa_prompt: Optional[torch.Tensor],
    ecapa_source: Optional[torch.Tensor],
    device: torch.device,
    n_mels: int,
    opts: SampleOptions,
) -> torch.Tensor:
    """Run CFG ODE sampling to generate mel frames.

    Returns: (T_total, n_mels) on CPU float32.
    """
    Tp = int(mel_prompt.size(0))
    Ts = int(mel_source.size(0))
    T = Tp + Ts

    # Pre-allocate on device (no grads)
    cond = torch.zeros(1, T, n_mels, device=device, dtype=torch.float32)
    cond[0, :Tp] = mel_prompt.to(device, dtype=torch.float32)
    loss_mask = torch.zeros(1, T, dtype=torch.bool, device=device)
    if Ts > 0:
        loss_mask[:, Tp:] = True

    if units_prompt.dim() == 1:
        units_full = torch.cat([units_prompt, units_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.long)
    else:
        units_full = torch.cat([units_prompt, units_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)

    ecapa_full = None
    ecapa_lengths = None
    if ecapa_prompt is not None and ecapa_source is not None:
        if ecapa_prompt.dim() == 1:
            ecapa_full = torch.cat([ecapa_prompt, ecapa_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.long)
        else:
            ecapa_full = torch.cat([ecapa_prompt, ecapa_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        ecapa_lengths = torch.tensor([int(ecapa_full.size(1))], device=device)

    target_len = torch.tensor([T], device=device)

    # Prepare unconditional path configs for model and strengths for combination
    uncond_cfgs = []
    uncond_strengths = []
    if opts.unconditional_paths is not None and len(opts.unconditional_paths) > 0:
        for spec in opts.unconditional_paths:
            # pass through drop flags to model
            uncond_cfgs.append({
                "drop_audio_cond": bool(spec.get("drop_audio_cond", True)),
                "drop_units": bool(spec.get("drop_units", False)),
                "drop_ecapa": bool(spec.get("drop_ecapa", True)),
            })
            uncond_strengths.append(float(spec.get("cfg_strength", opts.cfg_strength)))
    elif opts.cfg_strength > 1e-6:
        # default single unconditional
        uncond_cfgs = [{"drop_audio_cond": True, "drop_units": False, "drop_ecapa": True}]
        uncond_strengths = [float(opts.cfg_strength)]

    # Optional per-step schedule (validate shape)
    schedule = None
    if opts.cfg_strength_schedule is not None and len(uncond_cfgs) > 0:
        try:
            schedule = [list(map(float, row)) for row in opts.cfg_strength_schedule]
        except Exception:
            schedule = None

    # Autocast context for memory savings on CUDA
    use_cuda = (device.type == 'cuda')
    ac = torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True) if use_cuda else nullcontext()

    with torch.inference_mode(), ac:
        # Initial noise (match autocast dtype if using CUDA)
        dtype = torch.float16 if use_cuda else torch.float32
        x = torch.randn(1, T, n_mels, device=device, dtype=dtype)

        # Time schedule
        t = _time_schedule(opts.steps, device, x.dtype, use_epss=opts.use_epss, sway_sampling=opts.sway_sampling)

        # Current strengths (possibly updated each step from schedule)
        strengths_current = torch.tensor(uncond_strengths, device=device, dtype=x.dtype) if len(uncond_cfgs) > 0 else None

        def velocity_fn(t_scalar: torch.Tensor, x_state: torch.Tensor) -> torch.Tensor:
            has_cfg = len(uncond_cfgs) > 0
            if has_cfg:
                v_all = acoustic_model(
                    units=units_full,
                    target_len=target_len,
                    mels_size=T,
                    cond=cond,
                    x_t=x_state,
                    t=t_scalar.view(1),
                    cfg_infer=True,
                    ecapa=ecapa_full,
                    ecapa_lengths=ecapa_lengths,
                    loss_mask=loss_mask,
                    cfg_uncond=uncond_cfgs,
                )
                v_cond = v_all[:1]
                v_unconds = v_all[1:]

                s = strengths_current.view(-1, 1, 1)
                sum_s = s.sum()
                weighted_uncond = (s * v_unconds).sum(dim=0, keepdim=True)
                v = (1.0 + sum_s) * v_cond - weighted_uncond
                return v
            else:
                return acoustic_model(
                    units=units_full,
                    target_len=target_len,
                    mels_size=T,
                    cond=cond,
                    x_t=x_state,
                    t=t_scalar.view(1),
                    drop_audio_cond=False,
                    drop_units=False,
                    ecapa=ecapa_full,
                    ecapa_lengths=ecapa_lengths,
                    loss_mask=loss_mask,
                )

        # Integrate
        n_steps = len(t) - 1
        use_schedule = (schedule is not None and len(schedule) == n_steps and len(schedule[0]) == len(uncond_cfgs))
        for i in range(n_steps):
            if use_schedule and strengths_current is not None:
                strengths_current = torch.tensor(schedule[i], device=device, dtype=x.dtype)
            x = _ode_step(velocity_fn, x, t[i], t[i + 1], method=opts.solver)
        # Inject prompt region from ground-truth mel to preserve it
        x[:, :Tp, :] = cond[:, :Tp, :].to(x.dtype)
        mel = x.squeeze(0).to(torch.float32).cpu()

    return mel
