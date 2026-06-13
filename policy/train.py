from __future__ import annotations
import os
import warnings
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from inference.utils import load_acoustic_model
from policy.env import VCGuidanceEnv


def run_training(cfg: DictConfig):
	# Use the device specified in rl.train.device for both env/acoustic and PPO
	run_device = torch.device(str(cfg.rl.train.device))
	acoustic = load_acoustic_model(cfg, run_device)
	try:
		from stable_baselines3 import PPO
		from stable_baselines3.common.vec_env import DummyVecEnv
		from stable_baselines3.common.monitor import Monitor
		from stable_baselines3.common.logger import configure as sb3_configure
	except Exception:
		print("Stable-Baselines3 not installed. Please install: pip install 'stable-baselines3[extra]' \nRepo: https://github.com/DLR-RM/stable-baselines3")
		return

	def _make_env():
		# Wrap with Monitor to get episode stats in logs
		return Monitor(VCGuidanceEnv(cfg, acoustic, run_device))

	env = DummyVecEnv([_make_env])
	model = PPO(
		"MlpPolicy",
		env,
		verbose=2,
		seed=int(cfg.rl.train.seed),
		device=str(run_device),
		n_steps=int(cfg.rl.train.rollout_steps),
		batch_size=int(cfg.rl.train.batch_size),
	)
	# SB3 logger to stdout + CSV
	log_dir = Path(str(cfg.rl.output.dir)) / "sb3"
	os.makedirs(log_dir, exist_ok=True)
	new_logger = sb3_configure(str(log_dir), ["stdout", "csv"])
	model.set_logger(new_logger)

	print(f"Starting PPO training: total_timesteps={int(cfg.rl.train.total_timesteps)} n_steps={int(cfg.rl.train.rollout_steps)} batch_size={int(cfg.rl.train.batch_size)} device={run_device}")
	model.learn(total_timesteps=int(cfg.rl.train.total_timesteps), progress_bar=True)

	# Save the trained model and a sample schedule
	os.makedirs(str(cfg.rl.output.dir), exist_ok=True)
	model.save(os.path.join(str(cfg.rl.output.dir), "ppo_cfg_schedule"))
	print("Training complete. Model saved.")


if __name__ == "__main__":
	warnings.filterwarnings("ignore", category=FutureWarning)
	repo_root = Path(__file__).resolve().parents[1]
	base_cfg_path = repo_root / "configs" / "base_v1_soft_hifi_16khz.yaml"
	rl_cfg_path = repo_root / "configs" / "rl.yaml"
	if not base_cfg_path.exists():
		raise FileNotFoundError(f"Base config not found: {base_cfg_path}")
	if not rl_cfg_path.exists():
		raise FileNotFoundError(f"RL config not found: {rl_cfg_path}")
	base_cfg = OmegaConf.load(str(base_cfg_path))
	rl_cfg = OmegaConf.load(str(rl_cfg_path))
	cfg = OmegaConf.merge(base_cfg, rl_cfg)
	run_training(cfg) 