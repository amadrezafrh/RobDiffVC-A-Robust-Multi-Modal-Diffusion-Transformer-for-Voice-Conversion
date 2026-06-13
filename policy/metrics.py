from __future__ import annotations
from typing import Optional, Tuple
import torch
import torchaudio

from speechbrain.inference.speaker import EncoderClassifier


def _to_mono_16k(path: str) -> torch.Tensor:
	wav, sr = torchaudio.load(path)
	if wav.dim() == 2 and wav.size(0) > 1:
		wav = wav.mean(0, keepdim=True)
	if sr != 16000:
		wav = torchaudio.functional.resample(wav, sr, 16000)
	return wav


def speaker_similarity(path_a: str, path_b: str, device: str = 'cpu') -> float:
	clf = EncoderClassifier.from_hparams(
		source="speechbrain/spkrec-ecapa-voxceleb",
		run_opts={"device": device},
	)
	wa = _to_mono_16k(path_a).to(device)
	wb = _to_mono_16k(path_b).to(device)
	with torch.no_grad():
		ea = clf.encode_batch(wa).squeeze().cpu()
		eb = clf.encode_batch(wb).squeeze().cpu()
		sim = torch.nn.functional.cosine_similarity(ea, eb, dim=0).item()
	return float(sim)


def compute_reward(
	prompt_path: str,
	source_path: str,
	result_path: str,
	w_prompt_sim: float,
	w_source_sim: float,
	w_wer: float = 0.0,
	w_f0: float = 0.0,
	clamp_min: Optional[float] = None,
	clamp_max: Optional[float] = None,
	device: str = 'cpu',
) -> Tuple[float, dict]:
	# Speaker similarities
	sp_pr = speaker_similarity(prompt_path, result_path, device=device)
	sp_src = speaker_similarity(source_path, result_path, device=device)

	# Optional WER (placeholder returns 0.0 if not enabled)
	wer_val = 0.0
	# Optional F0 corr (placeholder 0.0)
	f0_corr = 0.0

	reward = 0.0
	reward += w_prompt_sim * sp_pr
	reward += w_source_sim * (1.0 - sp_src)
	reward += - w_wer * wer_val
	reward += w_f0 * f0_corr

	if clamp_min is not None or clamp_max is not None:
		lo = float(clamp_min) if clamp_min is not None else reward
		hi = float(clamp_max) if clamp_max is not None else reward
		reward = float(min(max(reward, lo), hi))

	info = {
		"speaker_sim_prompt": sp_pr,
		"speaker_sim_source": sp_src,
		"wer": wer_val,
		"f0_corr": f0_corr,
	}
	return reward, info 