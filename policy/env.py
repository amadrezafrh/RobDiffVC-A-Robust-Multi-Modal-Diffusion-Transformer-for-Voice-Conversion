from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import torch

try:
	import gymnasium as gym
	from gymnasium import spaces
except Exception:
	import gym as gym  # type: ignore
	from gym import spaces  # type: ignore

from policy.interactive_sampler import InteractiveSampler
from policy.metrics import compute_reward
from inference.utils import build_feature_extractors


class VCGuidanceEnv(gym.Env):
	metadata = {"render.modes": []}

	def __init__(self, cfg, acoustic_model, device: torch.device):
		super().__init__()
		self.cfg = cfg
		self.device = device
		self.model = acoustic_model
		self.source = str(cfg.rl.data.source)
		self.prompt = str(cfg.rl.data.prompt)
		max_sec = float(getattr(cfg.rl.sampler, 'max_seconds', 0.0))

		# Extract features once (reuse inference utils) with optional cropping
		sem_extractor, mel_extractor, timbre_extractor = build_feature_extractors(cfg, device)
		# Ensure timbre extractor is on the same device as inference (GPU)
		if timbre_extractor is not None:
			try:
				timbre_extractor.to(device)
			except Exception:
				pass
		from common.audio import load_audio as _la
		sr_sem = int(cfg.semantic.sample_rate)
		sr_mel = int(cfg.mel.sample_rate)
		src16, _ = _la(self.source, target_sr=sr_sem, mono=True)
		pr16, _ = _la(self.prompt, target_sr=sr_sem, mono=True)
		src24, _ = _la(self.source, target_sr=sr_mel, mono=True)
		pr24, _ = _la(self.prompt, target_sr=sr_mel, mono=True)
		if max_sec and max_sec > 0:
			max_s16 = int(max_sec * sr_sem)
			max_s24 = int(max_sec * sr_mel)
			src16 = src16[..., :max_s16]
			pr16 = pr16[..., :max_s16]
			src24 = src24[..., :max_s24]
			pr24 = pr24[..., :max_s24]
		with torch.inference_mode():
			units_src = sem_extractor.compute(src16.to(device)).cpu()
			units_pr = sem_extractor.compute(pr16.to(device)).cpu()
			mel_src = mel_extractor.compute(src24.to(device)).transpose(0, 1).cpu()
			mel_pr = mel_extractor.compute(pr24.to(device)).transpose(0, 1).cpu()
			if timbre_extractor is not None:
				ec_src = timbre_extractor.compute(src16.to(device)).cpu()
				ec_pr = timbre_extractor.compute(pr16.to(device)).cpu()
				if ec_src.dim() == 3 and ec_src.size(0) == 1:
					ec_src = ec_src.squeeze(0)
				if ec_pr.dim() == 3 and ec_pr.size(0) == 1:
					ec_pr = ec_pr.squeeze(0)
			else:
				ec_src = None
				ec_pr = None

		self.units_pr = units_pr
		self.units_src = units_src
		self.mel_pr = mel_pr
		self.mel_src = mel_src
		self.ec_pr = ec_pr
		self.ec_src = ec_src
		self.n_mels = int(cfg.mel.n_mels)

		self.uncond_cfgs = [dict(p) for p in cfg.rl.unconditional_paths]
		self.steps = int(cfg.rl.sampler.steps)
		self.solver = str(cfg.rl.sampler.solver)
		self.use_epss = bool(cfg.rl.sampler.use_epss)
		self.sway_sampling = None if cfg.rl.sampler.sway_sampling is None else float(cfg.rl.sampler.sway_sampling)

		self.bins = list(float(b) for b in cfg.rl.action.bins)
		self.K = len(self.uncond_cfgs)
		self.action_space = spaces.MultiDiscrete([len(self.bins)] * self.K)
		low = np.array([-1.0] * (1 + 1 + 1 + 2 * self.K), dtype=np.float32)
		high = np.array([+1e6] * (1 + 1 + 1 + 2 * self.K), dtype=np.float32)
		self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

		self.sampler: InteractiveSampler | None = None
		self.strength_cap = float(cfg.rl.action.max_total)
		self.episode_done = False

		# Instantiate vocoder once on the same device configured for training
		from vocoder.factory import create_vocoder
		self.voc = create_vocoder(self.cfg, device=str(self.device))

		# Prepare CSV for reward breakdown
		import os
		self.metrics_csv = os.path.join(str(cfg.rl.output.dir), "episode_metrics.csv")
		os.makedirs(str(cfg.rl.output.dir), exist_ok=True)
		if not os.path.exists(self.metrics_csv):
			with open(self.metrics_csv, "w") as f:
				f.write("episode,prompt_sim,source_sim,reward\n")
		self.episode_idx = 0

	def _strengths_from_action(self, action: np.ndarray) -> List[float]:
		vals = [self.bins[int(i)] for i in list(action)]
		if self.strength_cap is not None:
			t = sum(vals)
			if t > self.strength_cap + 1e-8:
				r = self.strength_cap / max(1e-9, t)
				vals = [v * r for v in vals]
		return vals

	def _obs_from_stats(self, stats: Dict[str, Any], step_idx: int) -> np.ndarray:
		vec: List[float] = []
		vec.append(float(step_idx / max(1, self.steps)))
		vec.append(float(stats.get("vc_mean", 0.0)))
		vec.append(float(stats.get("vc_l2", 0.0)))
		means = stats.get("vun_means", [])
		l2s = stats.get("vun_l2s", [])
		for k in range(self.K):
			m = float(means[k]) if k < len(means) else 0.0
			l2 = float(l2s[k]) if k < len(l2s) else 0.0
			vec.extend([m, l2])
		return np.asarray(vec, dtype=np.float32)

	def reset(self, *, seed: int | None = None, options: dict | None = None):  # type: ignore[override]
		super().reset(seed=seed)
		self.sampler = InteractiveSampler(
			acoustic_model=self.model,
			units_prompt=self.units_pr,
			units_source=self.units_src,
			mel_prompt=self.mel_pr,
			mel_source=self.mel_src,
			ecapa_prompt=self.ec_pr,
			ecapa_source=self.ec_src,
			device=self.device,
			n_mels=self.n_mels,
			uncond_cfgs=self.uncond_cfgs,
			steps=self.steps,
			solver=self.solver,
			use_epss=self.use_epss,
			sway_sampling=self.sway_sampling,
		)
		self.episode_done = False
		obs = np.zeros(self.observation_space.shape, dtype=np.float32)
		return obs, {}

	def step(self, action):  # type: ignore[override]
		assert self.sampler is not None
		if self.episode_done:
			return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}
		strengths = self._strengths_from_action(np.asarray(action))
		stats = self.sampler.step(strengths)
		done = (self.sampler.step_idx >= self.steps)
		if not done and stats is None:
			stats = {"vc_mean": 0.0, "vc_l2": 0.0, "vun_means": [0.0]*self.K, "vun_l2s": [0.0]*self.K}
		if done:
			mel = self.sampler.finalize()
			# Split result mel into prompt/source parts
			Tp = int(self.mel_pr.size(0))
			mel_prompt_out = mel[:Tp]
			mel_source_out = mel[Tp:]
			# Decode
			wav_full = self.voc.generate(mel.T)
			wav_pr = self.voc.generate(mel_prompt_out.T) if Tp > 0 else None
			wav_src = self.voc.generate(mel_source_out.T) if mel_source_out.numel() > 0 else None
			import torchaudio, os
			out_prefix = "outputs/rl/tmp"
			os.makedirs("outputs/rl", exist_ok=True)
			res_full = f"{out_prefix}_full.wav"
			torchaudio.save(res_full, wav_full.unsqueeze(0).cpu(), self.voc.sample_rate)
			res_src = f"{out_prefix}_source.wav"
			if wav_src is not None:
				torchaudio.save(res_src, wav_src.unsqueeze(0).cpu(), self.voc.sample_rate)
			else:
				res_src = res_full
			# Compute reward on SOURCE-ONLY result
			rw, info = compute_reward(
				prompt_path=self.prompt,
				source_path=self.source,
				result_path=res_src,
				w_prompt_sim=float(self.cfg.rl.reward.w_prompt_sim),
				w_source_sim=float(self.cfg.rl.reward.w_source_sim),
				w_wer=float(self.cfg.rl.reward.w_wer),
				w_f0=float(self.cfg.rl.reward.w_f0),
				clamp_min=self.cfg.rl.reward.clamp_reward_min,
				clamp_max=self.cfg.rl.reward.clamp_reward_max,
				device=str(self.device),
			)
			# Log breakdown
			ps = info.get("speaker_sim_prompt", float("nan"))
			ss = info.get("speaker_sim_source", float("nan"))
			print(f"[Episode {self.episode_idx}] reward={rw:.6f} prompt_sim={ps:.6f} source_sim={ss:.6f}")
			with open(self.metrics_csv, "a") as f:
				f.write(f"{self.episode_idx},{ps:.9f},{ss:.9f},{rw:.9f}\n")
			self.episode_idx += 1
			self.episode_done = True
			obs = self._obs_from_stats(stats, self.sampler.step_idx) if stats is not None else np.zeros(self.observation_space.shape, dtype=np.float32)
			return obs, float(rw), True, False, info
		else:
			obs = self._obs_from_stats(stats, self.sampler.step_idx)
			return obs, 0.0, False, False, {} 