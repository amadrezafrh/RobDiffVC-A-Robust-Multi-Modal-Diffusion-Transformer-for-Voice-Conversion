from __future__ import annotations
import os
from contextlib import nullcontext
import logging

from omegaconf import DictConfig, OmegaConf

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from acoustic.model import AcousticModel
from acoustic.data import (
    SingleAudioDataset,
    DynamicBatchSampler,
    create_dataset_from_config,
    prepare_flow_matching_inputs,
)
from acoustic.utils import EMA, Metric, save_checkpoint
from pathlib import Path
from acoustic.logger import TempLogger

log = logging.getLogger(__name__)


def _select_device(tp) -> torch.device:
    d = tp.get("device", None)
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if d is None:
        return torch.device("cuda:0") if has_cuda else torch.device("cpu")

    if isinstance(d, int):
        if has_cuda and d >= 0 and d < n:
            return torch.device(f"cuda:{d}")
        return torch.device("cuda:0") if has_cuda else torch.device("cpu")

    if isinstance(d, str):
        ds = d.strip().lower()
        if ds == "cpu":
            return torch.device("cpu")
        if ds.startswith("cuda"):
            if not has_cuda:
                return torch.device("cpu")
            if ":" in ds:
                try:
                    idx = int(ds.split(":", 1)[1])
                except Exception:
                    idx = 0
                if 0 <= idx < n:
                    return torch.device(f"cuda:{idx}")
                return torch.device("cuda:0")
            # plain "cuda"
            return torch.device("cuda:0")
        if ds.isdigit():
            idx = int(ds)
            if has_cuda and 0 <= idx < n:
                return torch.device(f"cuda:{idx}")
            return torch.device("cuda:0") if has_cuda else torch.device("cpu")

    return torch.device("cuda:0") if has_cuda else torch.device("cpu")


def _make_dataloaders(cfg: DictConfig):
    tp = cfg.train_params
    batch_size_type = tp.get("batch_size_type", "sample")
    frames_threshold = tp.get("frames_threshold")
    max_samples = tp.get("max_samples")

    # Datasets
    train_dataset = create_dataset_from_config(cfg, train=True)
    val_dataset   = create_dataset_from_config(cfg, train=False)

    if batch_size_type == "sample":
        train_loader = DataLoader(
            train_dataset,
            batch_size=tp["batch_size"],
            shuffle=True,
            collate_fn=train_dataset.pad_collate,
            num_workers=8,
            pin_memory=True,
            drop_last=True,
        )
    elif batch_size_type == "frame":
        from torch.utils.data import SequentialSampler
        base_sampler = SequentialSampler(train_dataset)
        dynamic_sampler = DynamicBatchSampler(
            base_sampler,
            frames_threshold=frames_threshold,
            max_samples=max_samples,
            random_seed=42,
            drop_residual=False,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=dynamic_sampler,
            collate_fn=train_dataset.pad_collate,
            num_workers=8,
            pin_memory=True,
        )
    else:
        raise ValueError(f"batch_size_type must be 'sample' or 'frame', got {batch_size_type}")

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        collate_fn=val_dataset.pad_collate,
        pin_memory=True,
    )

    return train_loader, val_loader


def _unpack_batch(batch, use_ecapa: bool):
    if use_ecapa:
        mels, units, mel_lengths, ecapa, ecapa_lengths = batch
        return mels, units, mel_lengths, ecapa, ecapa_lengths
    else:
        mels, units, mel_lengths = batch
        return mels, units, mel_lengths, None, None


def _validate(model, val_loader, cfg, device, frac_lengths_mask):
    model.eval()
    metric = Metric()
    use_ecapa = bool(cfg.model_params.get("use_ecapa", False))
    with torch.no_grad():
        for batch in val_loader:
            mels, units, mel_lengths, ecapa, ecapa_lengths = _unpack_batch(batch, use_ecapa)
            mels = mels.to(device)
            units = units.to(device)
            mel_lengths = mel_lengths.to(device)
            if ecapa is not None:
                ecapa = ecapa.to(device)
                ecapa_lengths = ecapa_lengths.to(device)

            cond, x_t, t, u_t, loss_mask = prepare_flow_matching_inputs(
                mels, mel_lengths, frac_lengths_mask=frac_lengths_mask, training=False
            )

            velocity_pred = model(
                units=units,
                target_len=mel_lengths,
                mels_size=mels.size(1),
                cond=cond,
                x_t=x_t,
                t=t,
                loss_mask=loss_mask,
                drop_audio_cond=False,
                drop_units=False,
                ecapa=ecapa,
                ecapa_lengths=ecapa_lengths,
            )

            if loss_mask.sum() > 0:
                loss = F.mse_loss(velocity_pred[loss_mask], u_t[loss_mask])
            else:
                loss = torch.tensor(0.0, device=mels.device)

            metric.update(float(loss))
    model.train()
    return metric.value


def train_acoustic(cfg: DictConfig):
    # Detect fine-tune mode (simple): if fine_tune_acoustic.enabled true, use that block as tp
    ft_cfg = cfg.get('fine_tune_acoustic')
    is_ft = bool(ft_cfg and ft_cfg.get('enabled'))
    tp = ft_cfg if is_ft else cfg.train_params
    if is_ft:
        log.info("mode=fine_tune (simple) loading pretrained model & optimizer, overriding LR")
    else:
        log.info("mode=pretrain")

    # Derive checkpoint directory name
    try:
        ds_name = str(cfg.dataset.name)
    except Exception:
        ds_name = 'libritts'
    subdir_tpl = tp.get('checkpoint_subdir', 'acoustic-v5-{ds_name}')
    try:
        subdir = str(subdir_tpl).format(ds_name=ds_name)
    except Exception:
        subdir = f'acoustic-v5-{ds_name}'
    ckpt_dir = os.path.join('checkpoints', subdir)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Logging
    log_dir = os.path.join(ckpt_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)
    temp_logger = TempLogger(Path(ckpt_dir) / 'temp_logs')

    # Save resolved config once
    try:
        with open(os.path.join(ckpt_dir, 'cfg.yaml'), 'w') as f:
            f.write(OmegaConf.to_yaml(cfg))
    except Exception:
        pass

    # Data (if fine-tuning, temporarily swap train_params for dataloader settings only)
    if is_ft:
        original_tp = cfg.train_params
        cfg.train_params = ft_cfg
        train_loader, val_loader = _make_dataloaders(cfg)
        cfg.train_params = original_tp
    else:
        train_loader, val_loader = _make_dataloaders(cfg)

    # Device
    device = _select_device(tp)
    log.info(f'device={device}')

    # Model
    model = AcousticModel(dict(cfg.model_params)).to(device)

    # Optimizer (created before potential load so param groups exist)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tp.learning_rate),
        betas=tuple(tp.betas),
        weight_decay=float(tp.weight_decay),
        eps=float(tp.eps),
    )

    # Load pretrained (model + optimizer) if fine-tuning
    if is_ft and ft_cfg.get('pretrained_ckpt'):
        ckpt_path = ft_cfg.get('pretrained_ckpt')
        if os.path.isfile(ckpt_path):
            log.info(f'[FT] loading checkpoint {ckpt_path}')
            ckpt = torch.load(ckpt_path, map_location=device)
            if 'acoustic-model' in ckpt:
                model.load_state_dict(ckpt['acoustic-model'], strict=True)
            else:
                # fallback to raw state dict
                model.load_state_dict(ckpt, strict=False)
            if 'optimizer' in ckpt:
                try:
                    optimizer.load_state_dict(ckpt['optimizer'])
                    log.info('[FT] optimizer state loaded')
                except Exception as e:
                    log.warning(f'[FT] optimizer load failed: {e}')
            # Override LR with fine-tune LR regardless of loaded optimizer state
            new_lr = float(tp.learning_rate)
            for g in optimizer.param_groups:
                g['lr'] = new_lr
            log.info(f'[FT] set optimizer lr={new_lr:.2e}')
            ckpt_has_ema = 'ema' in ckpt
        else:
            log.warning(f'[FT] checkpoint not found: {ckpt_path}')
            ckpt_has_ema = False
    else:
        ckpt_has_ema = False

    # Scheduler (same warmup+decay logic as original). If warmup_steps given as False/None, treat as 0.
    from torch.optim.lr_scheduler import LinearLR, SequentialLR
    n_epochs = int(tp.n_epochs)
    warmup_steps_raw = tp.get('warmup_steps', 0)
    grad_accum_steps = tp.get('grad_accum_steps')

    try:
        warmup_steps = int(warmup_steps_raw) if warmup_steps_raw not in (False, None) else 0
    except Exception:
        warmup_steps = 0
    total_steps = max(1, len(train_loader) * n_epochs // grad_accum_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    warm = LinearLR(optimizer, start_factor=1e-7, end_factor=1.0, total_iters=warmup_steps) if warmup_steps > 0 else LinearLR(optimizer, start_factor=1.0, end_factor=1.0, total_iters=1)
    decay = LinearLR(optimizer, start_factor=1.0, end_factor=1e-7, total_iters=decay_steps)
    scheduler = SequentialLR(optimizer, schedulers=[warm, decay], milestones=[warmup_steps])

    ema = EMA(model.named_parameters(), decay=float(tp.get('ema_decay', 0.999)))
    if is_ft and ckpt_has_ema and not ft_cfg.get('reset_ema', True):
        try:
            ema.load_state_dict(ckpt['ema'])
            log.info('[FT] EMA restored')
        except Exception as e:
            log.warning(f'[FT] EMA restore failed: {e}')

    grad_accum_steps = int(tp.grad_accum_steps)
    global_step = 0
    best_val = float('inf')
    frac_lengths_mask = tuple(tp.frac_lengths_mask)
    use_ecapa = bool(cfg.model_params.get('use_ecapa', False))

    for epoch in range(1, n_epochs + 1):
        model.train()
        avg_loss = Metric()
        for i, batch in enumerate(train_loader):
            with nullcontext():
                mels, units, mel_lengths, ecapa, ecapa_lengths = _unpack_batch(batch, use_ecapa)
                mels = mels.to(device)
                units = units.to(device)
                mel_lengths = mel_lengths.to(device)
                if ecapa is not None:
                    ecapa = ecapa.to(device)
                    ecapa_lengths = ecapa_lengths.to(device)

                cond, x_t, t, u_t, loss_mask = prepare_flow_matching_inputs(
                    mels, mel_lengths, frac_lengths_mask=frac_lengths_mask, training=True
                )

                drop_audio_cond, drop_units, drop_ecapa_cond = model.sample_cfg_dropout(training=True)

                velocity_pred = model(
                    units=units,
                    target_len=mel_lengths,
                    mels_size=mels.size(1),
                    cond=cond,
                    x_t=x_t,
                    t=t,
                    loss_mask=loss_mask,
                    drop_audio_cond=drop_audio_cond,
                    drop_units=drop_units,
                    drop_ecapa_cond=drop_ecapa_cond,
                    ecapa=ecapa,
                    ecapa_lengths=ecapa_lengths,
                )

                if loss_mask.sum() > 0:
                    elem = F.mse_loss(velocity_pred, u_t, reduction='none')
                    mask_exp = loss_mask.unsqueeze(-1).expand_as(elem)
                    masked = elem * mask_exp
                    loss = masked.sum() / mask_exp.sum()
                else:
                    loss = torch.tensor(0.0, device=mels.device, requires_grad=True)

                loss = loss / grad_accum_steps
                loss.backward()
                avg_loss.update(float(loss) * grad_accum_steps)

            global_step += 1
            if (i + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tp.clamp_weight))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update()

            if (global_step % int(tp.log_interval)) == 0:
                lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('train/loss', avg_loss.value, global_step)
                writer.add_scalar('train/learning_rate', lr, global_step)
                temp_logger.log_train(epoch, global_step, avg_loss.value, lr)
                log.info(f'epoch={epoch} step={global_step} loss={avg_loss.value:.6f} lr={lr:.2e}')
                avg_loss.reset()

            if (global_step % int(tp.val_interval)) == 0:
                val_loss = _validate(model, val_loader, cfg, device, frac_lengths_mask)
                lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('validation/loss', val_loss, global_step)
                temp_logger.log_val(epoch, global_step, val_loss, lr)
                new_best = val_loss < best_val
                if new_best:
                    best_val = val_loss
                log.info(f'validate epoch={epoch} step={global_step} val_loss={val_loss:.6f} lr={lr:.2e}')
                save_checkpoint(
                    checkpoint_dir=Path(ckpt_dir),
                    acoustic=model,
                    optimizer=optimizer,
                    step=global_step,
                    loss=val_loss,
                    best=new_best,
                    ema=ema,
                )

            if (global_step % int(tp.checkpoint_interval)) == 0:
                save_checkpoint(
                    checkpoint_dir=Path(ckpt_dir),
                    acoustic=model,
                    optimizer=optimizer,
                    step=global_step,
                    loss=0.0,
                    best=False,
                    ema=ema,
                )

    writer.close()
    log.info('training_finished')
