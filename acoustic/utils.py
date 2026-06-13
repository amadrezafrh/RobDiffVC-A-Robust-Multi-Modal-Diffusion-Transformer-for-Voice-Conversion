import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pylab as plt
from pathlib import Path
from contextlib import contextmanager
import logging

from vocoder.hifigan.generator import HifiganGenerator

logger = logging.getLogger("acoustic")


class EMA:
	def __init__(self, parameters, decay=0.999):
		parameters = list(parameters)
		self.param_names = [name for name, _ in parameters]
		self.params = [p for _, p in parameters]
		self.shadow_params = [p.clone().detach() for p in self.params]
		self.decay = decay

	def update(self):
		for param, shadow_param in zip(self.params, self.shadow_params):
			shadow_param.data = self.decay * shadow_param.data + (1.0 - self.decay) * param.data

	def state_dict(self):
		return {name: p.clone().detach() for name, p in zip(self.param_names, self.shadow_params)}

	def load_state_dict(self, state_dict):
		for i, name in enumerate(self.param_names):
			if name in state_dict:
				self.shadow_params[i].copy_(state_dict[name])
			else:
				logger.warning(f"EMA parameter {name} not found in state_dict.")

	@contextmanager
	def average_parameters(self):
		original_params = [p.clone().detach() for p in self.params]
		for param, shadow_param in zip(self.params, self.shadow_params):
			param.data.copy_(shadow_param.data)
		try:
			yield
		finally:
			for param, original_param in zip(self.params, original_params):
				param.data.copy_(original_param.data)


class Metric:
	def __init__(self):
		self.value = 0
		self.count = 0

	def update(self, value):
		self.count += 1
		self.value += (value - self.value) / self.count
		return self.value

	def reset(self):
		self.count = 0
		self.value = 0


def load_vocoder(device, model_path):
	hifi = HifiganGenerator()
	checkpoint = torch.load(model_path, map_location=device)
	# Directly load state dict; no consume_prefix stripping
	hifi.load_state_dict(checkpoint["generator"]["model"])
	del checkpoint
	return hifi


def save_checkpoint(checkpoint_dir: Path, acoustic, optimizer, step, loss, best, ema=None):
	checkpoint_dir.mkdir(exist_ok=True, parents=True)
	state = {
		"acoustic-model": acoustic.state_dict(),
		"optimizer": optimizer.state_dict(),
		"step": step,
		"loss": loss
	}
	if ema:
		state['ema'] = ema.state_dict()
	if best:
		torch.save(state, checkpoint_dir / "model-best.pt")
	else:
		torch.save(state, checkpoint_dir / f"model-{step}.pt")


def load_checkpoint(load_path, acoustic, optimizer, rank_or_device, ema=None):
	logger.info(f"Loading checkpoint from {load_path}")
	checkpoint = torch.load(load_path, map_location=rank_or_device)
	acoustic.load_state_dict(checkpoint["acoustic-model"])
	optimizer.load_state_dict(checkpoint["optimizer"])
	if ema and 'ema' in checkpoint:
		ema.load_state_dict(checkpoint['ema'])
	step = checkpoint["step"]
	loss = checkpoint["loss"]
	return step, loss


class EarlyStopper:
	def __init__(self, patience=1, min_delta=0):
		self.patience = patience
		self.min_delta = min_delta
		self.counter = 0
		self.min_validation_loss = float('inf')

	def early_stop(self, validation_loss):
		if validation_loss < self.min_validation_loss:
			self.min_validation_loss = validation_loss
			self.counter = 0
		elif validation_loss > (self.min_validation_loss + self.min_delta):
			self.counter += 1
			if self.counter >= self.patience:
				return True
		return False
