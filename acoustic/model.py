import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules.embeddings import TimestepEmbedding, InputEmbedding
from .modules.blocks import DiTBlock
from .modules.norms import AdaLayerNorm_Final
from .modules.upsampling import AdaptiveUnitsUpsampler, lengths_to_mask

warnings.warn(
    "Importing 'acoustic.model.AcousticModel' directly is deprecated; use 'vc.models.acoustic.model.AcousticModel' instead.",
    DeprecationWarning,
    stacklevel=2,
)

# --- Core Building Blocks ---

class DiffusionTransformer(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.d_model = cfg["d_model"]
		mel_dim = cfg["mel_dim"]
		ecapa_dim = cfg.get("ecapa_dim", 0)
		units_dim = cfg.get("units_dim", cfg["d_input"] - 2 * mel_dim - ecapa_dim)
		self.input_embed = InputEmbedding(
			mel_dim=mel_dim,
			units_dim=units_dim,
			out_dim=cfg["d_model"],
			ecapa_dim=ecapa_dim,
		)
		self.time_embed = TimestepEmbedding(cfg["d_model"])
		qk_norm = cfg.get("qk_norm", True)
		self.layers = nn.ModuleList([
			DiTBlock(
				d_model=cfg["d_model"],
				d_ff=cfg["d_ff"],
				n_heads=cfg["heads"],
				dropout=cfg["dropout"],
				qk_norm=qk_norm,
			)
			for _ in range(cfg["layers"])
		])
		self.norm_out = AdaLayerNorm_Final(self.d_model)
		self.output_proj = nn.Linear(self.d_model, cfg["mel_dim"])
		self.initialize_weights()

	def initialize_weights(self):
		for block in self.layers:
			# Zero-initialize AdaLN linear layers to stabilize deep transformers
			nn.init.constant_(block.attn_norm.linear.weight, 0)
			nn.init.constant_(block.attn_norm.linear.bias, 0)
		nn.init.constant_(self.norm_out.linear.weight, 0)
		nn.init.constant_(self.norm_out.linear.bias, 0)
		nn.init.constant_(self.output_proj.weight, 0)
		nn.init.constant_(self.output_proj.bias, 0)

	def forward(self, x_t, cond, units_aligned, t, mask=None, loss_mask=None, drop_audio_cond=False, drop_units=False, cfg_infer=False, ecapa_aligned=None, drop_ecapa_cond: bool = False, cfg_uncond=None):
		batch, seq_len = x_t.shape[0], x_t.shape[1]
		if cfg_infer:
			# Build conditional embedding (no drops)
			x_cond = self.input_embed(
				x_t, cond, units_aligned,
				loss_mask=loss_mask,
				drop_audio_cond=False,
				drop_units=False,
				ecapa_aligned=ecapa_aligned,
				drop_ecapa=False,
			)
			# Determine unconditional drop configurations
			uncond_specs = cfg_uncond if (cfg_uncond is not None and len(cfg_uncond) > 0) else [{"drop_audio_cond": True, "drop_units": False, "drop_ecapa": True}]
			# Build all unconditional embeddings according to specs
			x_list = [x_cond]
			for spec in uncond_specs:
				dac = bool(spec.get("drop_audio_cond"))
				du = bool(spec.get("drop_units"))
				de = bool(spec.get("drop_ecapa"))
				x_un = self.input_embed(
					x_t, cond, units_aligned,
					loss_mask=loss_mask,
					drop_audio_cond=dac,
					drop_units=du,
					ecapa_aligned=ecapa_aligned,
					drop_ecapa=de,
				)
				x_list.append(x_un)
			x = torch.cat(x_list, dim=0)
			# Repeat time, mask, and loss_mask to match stacked batch
			stack_count = len(x_list)
			t_embed = self.time_embed(torch.cat([t for _ in range(stack_count)], dim=0))
			if mask is not None:
				mask = torch.cat([mask for _ in range(stack_count)], dim=0)
			if loss_mask is not None:
				loss_mask = torch.cat([loss_mask for _ in range(stack_count)], dim=0)
		else:
			# training or single pass inference
			x = self.input_embed(x_t, cond, units_aligned, loss_mask=loss_mask, drop_audio_cond=drop_audio_cond, drop_units=drop_units, ecapa_aligned=ecapa_aligned, drop_ecapa=drop_ecapa_cond)
		if mask is not None:
			x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
		if not cfg_infer:
			t_embed = self.time_embed(t)
		for layer in self.layers:
			x = layer(x, t_embed, mask=mask)
		x = self.norm_out(x, t_embed)
		x = self.output_proj(x)
		return x


class AcousticModel(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.debug_dump_once = False
		self.content_embedding_type = cfg.get("content_embedding_type")
		self.n_clusters = cfg.get("n_clusters")
		self.audio_drop_prob = cfg.get("audio_drop_prob")
		self.units_drop_prob = cfg.get("units_drop_prob")
		self.ecapa_drop_prob = cfg.get("ecapa_drop_prob", 0.0)
		self.all_null_prob = cfg.get("all_null_prob", 0.15)
		# ECAPA config
		self.use_ecapa = cfg.get("use_ecapa", False)
		self.ecapa_discrete = cfg.get("ecapa_discrete", False)
		self.ecapa_clusters = cfg.get("ecapa_n_clusters", None)
		# new: separate ECAPA embedding/output dim (distinct from unified_dim)
		self.ecapa_dim = cfg.get("ecapa_out_dim", cfg.get("ecapa_dim", 0)) if self.use_ecapa else 0

		if self.content_embedding_type == "disc":
			self.token_embedding = nn.Embedding(
				num_embeddings=self.n_clusters + 1,
				embedding_dim=cfg["unified_dim"],
				padding_idx=self.n_clusters
			)
			units_input_dim = cfg["unified_dim"]
		else:
			self.token_embedding = None
			units_input_dim = cfg["unified_dim"]
		self.units_upsampler = AdaptiveUnitsUpsampler(
			input_dim=units_input_dim,
			hidden_dim=cfg["hidden_dim"],
			output_dim=cfg["unified_dim"]
		)
		# ECAPA downsampler/embedding to ecapa_out_dim, then will be concatenated in InputEmbedding
		if self.use_ecapa:
			from .modules.upsampling import SimpleTimeDownsampler
			if self.ecapa_discrete:
				padding_idx = self.ecapa_clusters if self.ecapa_clusters is not None else 0
				self.ecapa_down = SimpleTimeDownsampler(out_dim=self.ecapa_dim, discrete=True, n_clusters=self.ecapa_clusters, padding_idx=padding_idx)
			else:
				# continuous 128-d -> project to ecapa_out_dim inside downsampler
				self.ecapa_down = SimpleTimeDownsampler(out_dim=self.ecapa_dim, discrete=False)
		else:
			self.ecapa_down = None
			self.ecapa_dim = 0
		# Patch diffusion input dims
		diff_cfg = dict(cfg["diffusion_transformer"])
		diff_cfg["ecapa_dim"] = self.ecapa_dim
		diff_cfg["units_dim"] = cfg["unified_dim"]
		# recompute d_input: masked_mel (mel_dim) + x_t (mel_dim) + units (unified_dim) + optional ecapa_dim
		expected_d_input = diff_cfg["mel_dim"] * 2 + diff_cfg["units_dim"] + (self.ecapa_dim if self.use_ecapa else 0)
		if diff_cfg.get("d_input") != expected_d_input:
			diff_cfg["d_input"] = expected_d_input
		self.diff_model = DiffusionTransformer(diff_cfg)

	def forward(self, units, target_len, mels_size, cond, x_t, t, mask=None, loss_mask=None, drop_audio_cond=False, drop_units=False, drop_ecapa_cond=False, cfg_infer=False, ecapa=None, ecapa_lengths=None, **kwargs):
		if self.content_embedding_type == "disc":
			units_embedded = self.token_embedding(units)
		else:
			units_embedded = units
		units_aligned = self.units_upsampler(units_embedded, mels_size, lengths=target_len)
		if mask is None:
			B, T = x_t.shape[:2]
			device = x_t.device
			mask = torch.arange(T, device=device).expand(B, T) < target_len.unsqueeze(1)
		# ECAPA path: downsample to mel length and apply same masking as masked_mel
		ecapa_aligned = None
		if self.use_ecapa and ecapa is not None:
			# target_Tmax: mels_size (max T in batch), output lengths: target_len, input lengths: ecapa_lengths if provided
			ecapa_aligned = self.ecapa_down(ecapa, mels_size, target_len, x_lengths=ecapa_lengths)
			if loss_mask is not None:
				ecapa_aligned = ecapa_aligned.masked_fill(loss_mask.unsqueeze(-1), 0.0)
		# Allow passing multiple unconditional path specs via kwargs
		cfg_uncond = kwargs.get("cfg_uncond", None)
		velocity_pred = self.diff_model(
			x_t=x_t,
			cond=cond,
			units_aligned=units_aligned,
			t=t,
			mask=mask,
			loss_mask=loss_mask,
			drop_audio_cond=drop_audio_cond,
			drop_units=drop_units,
			cfg_infer=cfg_infer,
			ecapa_aligned=ecapa_aligned,
			drop_ecapa_cond=drop_ecapa_cond,
			cfg_uncond=cfg_uncond,
		)
		return velocity_pred

	def sample_cfg_dropout(self, training=True):
		if not training:
			return False, False, False
		import random
		# Independent Bernoulli per modality
		drop_audio_cond = random.random() < float(self.audio_drop_prob or 0.0)
		drop_units = random.random() < float(self.units_drop_prob or 0.0)
		drop_ecapa = (random.random() < float(self.ecapa_drop_prob or 0.0)) if self.use_ecapa else False
		# Occasionally force all-null to train true unconditional path
		if random.random() < float(self.all_null_prob or 0.0):
			drop_audio_cond = True
			drop_units = True
			drop_ecapa = True if self.use_ecapa else False
		
		# if drop_audio_cond and drop_ecapa:
		# 	# If both audio and units are dropped, ensure ecapa is also dropped if it exists
		# 	if drop_units==False:
		# 		drop_ecapa = False
		# 		drop_audio_cond = False
		# 		drop_units = False

		return drop_audio_cond, drop_units, drop_ecapa
