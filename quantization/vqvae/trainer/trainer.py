from __future__ import annotations
import os
import math
import logging
import csv
from omegaconf import DictConfig

import torch
import torch.nn as nn

from hydra.utils import to_absolute_path as abspath

from quantization.vqvae.data.dataset import make_dataloader as make_wav_dataloader
from quantization.vqvae.models.vqvae import VQVAE
from quantization.vqvae.losses.vq import diversity_loss_from_indices
from quantization.vqvae.utils.checkpoint import save_checkpoint
from quantization.vqvae.utils.metrics import snr_db


def _setup_logging(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train.log")
    logger = logging.getLogger("vqvae.trainer")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    csv_path = os.path.join(out_dir, "metrics.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "total", "recon", "commit", "div", "snr_db", "perplexity", "usage_frac", "lr"]) 

    return logger, csv_path


def set_seed(seed: int):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(cfg: DictConfig) -> torch.device:
    dev_cfg = None
    try:
        dev_cfg = cfg.vqvae.get("device", None)
    except Exception:
        dev_cfg = None

    if dev_cfg is not None:
        if isinstance(dev_cfg, int):
            if torch.cuda.is_available():
                return torch.device(f"cuda:{int(dev_cfg)}")
            else:
                return torch.device("cpu")
        if isinstance(dev_cfg, str):
            d = dev_cfg.lower()
            if d == "cpu":
                return torch.device("cpu")
            if d == "mps" and torch.backends.mps.is_available():
                return torch.device("mps")
            if d.startswith("cuda"):
                if torch.cuda.is_available():
                    return torch.device(d if ":" in d else "cuda:0")
                else:
                    return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: DictConfig, device: torch.device) -> VQVAE:
    mcfg = cfg.vqvae.model
    dcfg = cfg.vqvae.decoder
    model = VQVAE(
        dim_in=int(cfg.vqvae.model.dim_in),
        dim_latent=int(cfg.vqvae.model.dim_latent),
        codebook_size=int(cfg.vqvae.model.codebook_size),
        ema_decay=float(cfg.vqvae.model.ema_decay),
        decoder_type=str(cfg.vqvae.decoder.type),
        conformer_cfg=dict(cfg.vqvae.decoder.conformer),
        use_embedder=True,
        sample_rate=cfg.dataset.sample_rate if hasattr(cfg.dataset, 'sample_rate') else 16000,
    ).to(device)

    return model


def build_optim(cfg: DictConfig, model: nn.Module):
    ocfg = cfg.vqvae.optim
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(ocfg.lr),
        betas=tuple(ocfg.betas),
        weight_decay=float(ocfg.weight_decay),
    )

    warmup = int(ocfg.warmup_steps)
    max_steps = int(ocfg.max_steps)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = (step - warmup) / float(max(1, max_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def train_vqvae(cfg: DictConfig):
    set_seed(int(cfg.get("seed", 1337)))

    out_dir    = abspath(cfg.vqvae.logging.out_dir)
    logger, csv_path = _setup_logging(out_dir)

    device = select_device(cfg)

    train_glob = abspath(cfg.vqvae.data.train_glob)
    dev_glob   = abspath(cfg.vqvae.data.dev_glob)

    os.makedirs(out_dir, exist_ok=True)

    logger.info(f"Using device: {device}")
    logger.info(f"Output dir:   {out_dir}")
    logger.info(f"Train glob:   {train_glob}")
    logger.info(f"Dev glob:     {dev_glob}")

    # Always build wav dataloaders (raw audio -> embedded frames inside model)
    logger.info("Building wav dataloaders (raw audio -> embedded frames)...")
    train_loader = make_wav_dataloader(
        split="train",
        train_glob=train_glob,
        dev_glob=dev_glob,
        sample_rate=cfg.dataset.sample_rate if hasattr(cfg.dataset, 'sample_rate') else 16000,
        frame_crop_min=cfg.vqvae.data.frame_crop_min,
        frame_crop_max=cfg.vqvae.data.frame_crop_max,
        batch_size=cfg.vqvae.optim.batch_size,
        num_workers=cfg.vqvae.data.num_workers,
        pin_memory=cfg.vqvae.data.pin_memory,
    )
    dev_loader = make_wav_dataloader(
        split="dev",
        train_glob=train_glob,
        dev_glob=dev_glob,
        sample_rate=cfg.dataset.sample_rate if hasattr(cfg.dataset, 'sample_rate') else 16000,
        frame_crop_min=cfg.vqvae.data.frame_crop_min,
        frame_crop_max=cfg.vqvae.data.frame_crop_max,
        batch_size=cfg.vqvae.optim.batch_size,
        num_workers=max(0, cfg.vqvae.data.num_workers // 2),
        pin_memory=cfg.vqvae.data.pin_memory,
    )

    model = VQVAE(
        dim_in=int(cfg.vqvae.model.dim_in),
        dim_latent=int(cfg.vqvae.model.dim_latent),
        codebook_size=int(cfg.vqvae.model.codebook_size),
        ema_decay=float(cfg.vqvae.model.ema_decay),
        decoder_type=str(cfg.vqvae.decoder.type),
        conformer_cfg=dict(cfg.vqvae.decoder.conformer),
        use_embedder=True,
        sample_rate=cfg.dataset.sample_rate if hasattr(cfg.dataset, 'sample_rate') else 16000,
    ).to(device)

    opt, sched = build_optim(cfg, model)

    commit_w = float(cfg.vqvae.model.commitment_weight)
    div_w    = float(cfg.vqvae.model.diversity_weight)
    max_steps = int(cfg.vqvae.optim.max_steps)
    log_every = int(cfg.vqvae.logging.log_every)
    eval_every = int(cfg.vqvae.logging.eval_every)
    ckpt_every = int(cfg.vqvae.logging.ckpt_every)

    step = 0
    model.train()
    train_iter = iter(train_loader)

    logger.info("Starting training loop...")
    while step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        # Raw wav batch
        wavs = batch["wav"].to(device, non_blocking=True)  # [B, T]
        # Waveform mask currently unused after embedder (frame-level mask rebuilt internally if needed)

        opt.zero_grad(set_to_none=True)
        recon, losses, indices_list, stats = model(wavs, mask=None)
        commit_loss = losses["commit"]
        recon_loss  = losses["recon"]
        div_loss    = diversity_loss_from_indices(indices_list, codebook_size=int(cfg.vqvae.model.codebook_size)).to(device)

        if not torch.isfinite(recon_loss):
            logger.warning(f"recon_loss is NaN/Inf at step {step}; setting to 0 and skipping its grad.")
            recon_loss = torch.zeros((), device=device)
        if not torch.isfinite(commit_loss):
            logger.warning(f"commit_loss is NaN/Inf at step {step}; setting to 0.")
            commit_loss = torch.zeros((), device=device)
        if not torch.isfinite(div_loss):
            logger.warning(f"div_loss is NaN/Inf at step {step}; setting to 0.")
            div_loss = torch.zeros((), device=device)

        total_loss  = recon_loss + commit_w * commit_loss + div_w * div_loss

        if not torch.isfinite(total_loss):
            logger.warning(f"total_loss is NaN/Inf at step {step}; skipping optimization step.")
            step += 1
            continue

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.vqvae.optim.grad_clip))
        opt.step()
        sched.step()

        if (step % log_every) == 0:
            # Cannot compute SNR without original frame tensor; skip or approximate later
            cur_snr = 0.0
            lr = opt.param_groups[0]["lr"]
            logger.info(
                f"step={step} total={float(total_loss):.4f} recon={float(recon_loss):.4f} "
                f"commit={float(commit_loss):.4f} div={float(div_loss):.4f} snr_db={cur_snr:.2f} "
                f"ppx={float(stats['perplexity']):.1f} used={float(stats['usage_frac']):.3f} lr={lr:.2e}"
            )
            try:
                with open(csv_path, "a", newline="") as f:
                    w = csv.writer(f)
                    w.writerow([
                        step,
                        float(total_loss),
                        float(recon_loss),
                        float(commit_loss),
                        float(div_loss),
                        float(cur_snr),
                        float(stats['perplexity']),
                        float(stats['usage_frac']),
                        float(lr),
                    ])
            except Exception:
                pass

        if (step % eval_every) == 0 and step > 0:
            eval_recon = 0.0
            eval_n = 0
            model.eval()
            with torch.no_grad():
                for i, b in enumerate(dev_loader):
                    wavs_d = b["wav"].to(device)
                    recon_d, l_d, _, _ = model(wavs_d, mask=None)
                    eval_recon += float(l_d["recon"])
                    eval_n += 1
                    if i >= 9:
                        break
            model.train()
            eval_recon /= max(1, eval_n)
            logger.info(f"eval@step={step} dev_recon={eval_recon:.4f}")

            if (step % (ckpt_every * eval_every)) == 0:
                ckpt_path = os.path.join(out_dir, f"vqvae_step{step}.pt")
                save_checkpoint(ckpt_path, model, opt, sched, step, extra={"dev_recon": eval_recon})
                logger.info(f"ckpt saved -> {ckpt_path}")

        step += 1

    logger.info("Training complete.")
