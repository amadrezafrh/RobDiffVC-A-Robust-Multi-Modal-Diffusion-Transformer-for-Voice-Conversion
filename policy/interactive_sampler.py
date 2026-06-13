from __future__ import annotations
from typing import Optional, List, Dict
import torch

from inference.sampler import SampleOptions, _time_schedule, _ode_step


class InteractiveSampler:
	"""
	Step-wise interface over the diffusion sampler to enable per-step CFG control.
	- Prepares concatenated inputs (prompt+source) once.
	- Exposes step(t_i->t_{i+1}) that accepts per-path strengths for this step.
	- Tracks x state and provides velocity stats for observations.
	"""
	def __init__(
		self,
		acoustic_model,
		units_prompt: torch.Tensor,
		units_source: torch.Tensor,
		mel_prompt: torch.Tensor,
		mel_source: torch.Tensor,
		ecapa_prompt: Optional[torch.Tensor],
		ecapa_source: Optional[torch.Tensor],
		device: torch.device,
		n_mels: int,
		uncond_cfgs: List[Dict],
		steps: int,
		solver: str = "euler",
		use_epss: bool = False,
		sway_sampling: Optional[float] = None,
	):
		self.device = device
		self.model = acoustic_model
		self.n_mels = n_mels
		self.uncond_cfgs = list(uncond_cfgs)
		self.solver = solver
		self.steps = int(steps)
		self.t = None

		Tp = int(mel_prompt.size(0))
		Ts = int(mel_source.size(0))
		self.T = Tp + Ts
		self.Tp = Tp
		cond = torch.zeros(1, self.T, n_mels, device=device, dtype=torch.float32)
		cond[0, :Tp] = mel_prompt.to(device, dtype=torch.float32)
		self.cond = cond
		loss_mask = torch.zeros(1, self.T, dtype=torch.bool, device=device)
		if Ts > 0:
			loss_mask[:, Tp:] = True
		self.loss_mask = loss_mask

		if units_prompt.dim() == 1:
			units_full = torch.cat([units_prompt, units_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.long)
		else:
			units_full = torch.cat([units_prompt, units_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
		self.units_full = units_full

		ecapa_full = None
		ecapa_lengths = None
		if ecapa_prompt is not None and ecapa_source is not None:
			if ecapa_prompt.dim() == 1:
				ecapa_full = torch.cat([ecapa_prompt, ecapa_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.long)
			else:
				ecapa_full = torch.cat([ecapa_prompt, ecapa_source], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
			ecapa_lengths = torch.tensor([int(ecapa_full.size(1))], device=device)
		self.ecapa_full = ecapa_full
		self.ecapa_lengths = ecapa_lengths

		self.target_len = torch.tensor([self.T], device=device)

		# init x (float32 to avoid dtype mismatches) and time schedule
		self.x = torch.randn(1, self.T, n_mels, device=device, dtype=torch.float32)
		self.t = _time_schedule(self.steps, device, self.x.dtype, use_epss=use_epss, sway_sampling=sway_sampling)
		self.step_idx = 0

	def _forward_all(self, t_scalar: torch.Tensor, x_state: torch.Tensor):
		with torch.no_grad():
			v_all = self.model(
				units=self.units_full,
				target_len=self.target_len,
				mels_size=self.T,
				cond=self.cond,
				x_t=x_state,
				t=t_scalar.view(1).to(torch.float32),
				cfg_infer=True,
				ecapa=self.ecapa_full,
				ecapa_lengths=self.ecapa_lengths,
				loss_mask=self.loss_mask,
				cfg_uncond=self.uncond_cfgs,
			)
		v_cond = v_all[:1]
		v_unconds = v_all[1:]
		return v_cond, v_unconds

	def step(self, strengths: List[float]):
		"""Advance one ODE step using given strengths for unconditional paths.
		Returns velocity summaries for observations.
		"""
		assert len(strengths) == len(self.uncond_cfgs), "strengths size must match number of unconditional paths"
		if self.step_idx >= (len(self.t) - 1):
			return None
		t0 = self.t[self.step_idx]
		t1 = self.t[self.step_idx + 1]
		strengths_t = torch.tensor(strengths, device=self.device, dtype=self.x.dtype)

		def f(ts, xs):
			with torch.no_grad():
				v_c, v_uns = self._forward_all(ts, xs)
				s = strengths_t.view(-1, 1, 1)
				v = (1.0 + s.sum()) * v_c - (s * v_uns).sum(dim=0, keepdim=True)
				return v

		# collect stats before stepping
		v_c0, v_uns0 = self._forward_all(t0, self.x)
		with torch.no_grad():
			vc_mean = float(v_c0.mean().item())
			vc_l2 = float(torch.linalg.vector_norm(v_c0).item())
			vu_stats = [
				(float(u.mean().item()), float(torch.linalg.vector_norm(u).item())) for u in v_uns0
			]
		# step
		self.x = _ode_step(f, self.x, t0, t1, method=self.solver)
		self.step_idx += 1
		return {
			"vc_mean": vc_mean,
			"vc_l2": vc_l2,
			"vun_means": [m for (m, l2) in vu_stats],
			"vun_l2s": [l2 for (m, l2) in vu_stats],
		}

	def finalize(self) -> torch.Tensor:
		# inject prompt region
		self.x[:, :self.Tp, :] = self.cond[:, :self.Tp, :].to(self.x.dtype)
		return self.x.squeeze(0).to(torch.float32).cpu() 