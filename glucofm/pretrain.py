# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Self-supervised pretraining losses, schedules, and driver for GlucoFM."""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import io
import math
import os
import random
import time
from typing import Any, TypeAlias

from absl import logging
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch import optim
from torch.amp import GradScaler
from torch.nn import functional as F
from torch.optim import lr_scheduler
from torch.utils import data as torch_data

if __package__:
  from . import config as config_lib
  from . import data as data_lib
  from . import embeddings
  from . import model as model_lib
else:
  import config as config_lib
  import data as data_lib
  import embeddings
  import model as model_lib

VAL_MASK_RATIO: float = 0.55
_LOSS_EPS: float = 1e-8
TableInput: TypeAlias = (
    str
    | os.PathLike[str]
    | pd.DataFrame
    | Sequence[str | os.PathLike[str] | pd.DataFrame]
)


def seed_everything(seed: int) -> None:
  """Seeds Python, NumPy, and PyTorch RNG states for reproducibility."""
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False


class PhysioPretrainingLoss(nn.Module):
  """Computes Masked Contextual Representation (MCR) and next-hour TD losses."""

  def __init__(
      self,
      lambda_jepa: float,
      lambda_kinematic: float,
      mcr_target_rms: float,
      mcr_rms_floor: float,
  ) -> None:
    """Initializes the instance.

    Args:
      lambda_jepa: Loss weight for Masked Contextual Representation (MCR).
      lambda_kinematic: Loss weight for next-hour Temporal Dynamics (TD).
      mcr_target_rms: Target RMS scale for MCR target normalization after
        projecting out 24-hour and 12-hour circadian harmonics within observed
        patch slots.
      mcr_rms_floor: Lower bound on estimated RMS before division.
    """
    super().__init__()
    self.lambda_jepa = float(lambda_jepa)
    self.lambda_kinematic = float(lambda_kinematic)
    self.mcr_target_rms = float(mcr_target_rms)
    self.mcr_rms_floor = float(mcr_rms_floor)

  def _compute_kinematic_loss(
      self,
      preds: Mapping[str, torch.Tensor],
      targets: Mapping[str, torch.Tensor],
      patch_density: torch.Tensor,
      patch_mask: torch.Tensor,
  ) -> torch.Tensor:
    """Computes next-hour State/Event Temporal Dynamics (TD) Smooth L1 loss."""
    batch_size, num_patches = patch_density.shape[:2]
    base_loss_k_e = F.smooth_l1_loss(
        preds['kinematic_pred_e'],
        targets['kinematic_target_e'],
        reduction='none',
    ).mean(dim=-1)
    base_loss_k_s = F.smooth_l1_loss(
        preds['kinematic_pred_s'],
        targets['kinematic_target_s'],
        reduction='none',
    ).mean(dim=-1)
    base_hardware_mask = patch_density[:, :-1] * patch_density[:, 1:]
    kinematic_mask = base_hardware_mask * (~patch_mask[:, :-1]).float()
    valid_kine_ratio = kinematic_mask.sum() / (
        batch_size * (num_patches - 1) + _LOSS_EPS
    )
    if valid_kine_ratio < 0.05:
      return torch.tensor(0.0, device=patch_density.device)
    denom = kinematic_mask.sum() + _LOSS_EPS
    loss_k_e = (base_loss_k_e * kinematic_mask).sum() / denom
    loss_k_s = (base_loss_k_s * kinematic_mask).sum() / denom
    return (loss_k_e + loss_k_s) * 0.5

  def _compute_jepa_loss(
      self,
      preds: Mapping[str, torch.Tensor],
      targets: Mapping[str, torch.Tensor],
      patch_density: torch.Tensor,
      patch_mask: torch.Tensor,
      start_idx: torch.Tensor,
  ) -> torch.Tensor:
    """Computes Masked Contextual Representation (MCR) Smooth L1 loss."""
    jepa_loss_mask = patch_density * patch_mask.float()
    pred_u = preds['jepa_unified']
    tgt_u = targets['jepa_unified'].detach()
    no_autocast_ctx = (
        torch.autocast(device_type=tgt_u.device.type, enabled=False)
        if tgt_u.device.type in ('cuda', 'cpu')
        else contextlib.nullcontext()
    )
    with torch.no_grad(), no_autocast_ctx:
      tgt_fp32 = tgt_u.float()
      obs_patch = (patch_density > 0).to(dtype=torch.float32).unsqueeze(-1)
      slot_counts = obs_patch.sum(dim=0, keepdim=True)
      valid_slots = (slot_counts >= 2.0).to(dtype=torch.float32)
      slot_denom = slot_counts.clamp_min(1.0)
      slot_mean = (tgt_fp32 * obs_patch).sum(dim=0, keepdim=True) / slot_denom
      centered = (tgt_fp32 - slot_mean) * obs_patch
      valid_mask_3d = obs_patch * valid_slots
      valid_mask_2d = valid_mask_3d.squeeze(-1)
      if float(valid_mask_2d.sum().item()) >= 8.0:
        num_patches = tgt_fp32.shape[1]
        d_model = tgt_fp32.shape[-1]
        patch_offsets = torch.arange(
            num_patches, device=tgt_fp32.device, dtype=torch.float32
        ) * float(config_lib.PATCH_SIZE)
        abs_time = torch.remainder(
            patch_offsets.unsqueeze(0) + start_idx.float().unsqueeze(1),
            float(config_lib.POINTS_PER_WINDOW),
        )
        theta = (2.0 * math.pi / float(config_lib.POINTS_PER_WINDOW)) * abs_time
        clock_raw = torch.stack(
            (
                torch.ones_like(theta),
                torch.sin(theta),
                torch.cos(theta),
                torch.sin(2.0 * theta),
                torch.cos(2.0 * theta),
            ),
            dim=-1,
        )
        clock_slot_mean = (clock_raw * obs_patch).sum(
            dim=0, keepdim=True
        ) / slot_denom
        clock_centered = (
            (clock_raw - clock_slot_mean) * valid_mask_3d
        ).reshape(-1, 5)
        y_centered = (centered * valid_slots).reshape(-1, d_model)
        gram = clock_centered.T @ clock_centered + 1e-6 * torch.eye(
            5, device=tgt_fp32.device, dtype=torch.float32
        )
        rhs = clock_centered.T @ y_centered
        beta = torch.linalg.solve(gram, rhs)
        clock_proj = clock_centered @ beta
        residual = (y_centered - clock_proj) * valid_mask_2d.view(-1, 1)
        denom_var = valid_mask_2d.sum() * float(d_model)
        physio_rms = torch.sqrt(residual.pow(2).sum() / denom_var + _LOSS_EPS)
        gain: float = self.mcr_target_rms / max(
            float(physio_rms.item()), self.mcr_rms_floor
        )
      else:
        gain = 1.0
    base_loss_u = F.smooth_l1_loss(
        pred_u * gain,
        tgt_u * gain,
        reduction='none',
    ).mean(dim=-1)
    return (base_loss_u * jepa_loss_mask).sum() / (
        jepa_loss_mask.sum() + _LOSS_EPS
    )

  def forward(
      self,
      preds: Mapping[str, torch.Tensor],
      targets: Mapping[str, torch.Tensor],
      sensor_mask: torch.Tensor,
      patch_mask: torch.Tensor,
      start_idx: torch.Tensor,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Computes the two-term pretraining loss and detached component metrics.

    Args:
      preds: `'predictions'` of `PhysioCgmModel.forward`.
      targets: `'targets'` of `PhysioCgmModel.forward`.
      sensor_mask: Physical target observation mask `[batch, seq_len, 1]`; its
        per-patch mean weights MCR reconstruction and TD transitions.
      patch_mask: Boolean `[batch, num_patches]` synthetic patch mask.
      start_idx: `[batch]` 5-minute grid start indices within the 24-hour day.

    Returns:
      Tuple `(total_loss, metrics)` with detached `'loss_jepa_unified'` and
      `'loss_kinematic'`.
    """
    batch_size = sensor_mask.shape[0]
    num_patches = preds['jepa_unified'].shape[1]
    patch_density = sensor_mask.view(batch_size, num_patches, -1).mean(dim=-1)
    loss_jepa = self._compute_jepa_loss(
        preds, targets, patch_density, patch_mask, start_idx=start_idx
    )
    loss_kine = self._compute_kinematic_loss(
        preds, targets, patch_density, patch_mask
    )
    total_loss = (
        loss_jepa * self.lambda_jepa + loss_kine * self.lambda_kinematic
    )
    return total_loss, {
        'loss_jepa_unified': loss_jepa.detach(),
        'loss_kinematic': loss_kine.detach(),
    }


def compute_dataset_scale_factors(
    train_loader: torch_data.DataLoader,
    stats_block: model_lib.PhysioStatsBlock,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Profiles training batches to estimate 99th-percentile physical scales.

  Args:
    train_loader: Training `DataLoader` yielding `(batch_x, batch_m, ...)`.
    stats_block: `PhysioStatsBlock` instance used to extract raw patch stats.
    device: Target computation device.

  Returns:
    Tuple `(state_scales, event_scales)` rounded up to multiples of 5.0.
  """
  all_state_stats: list[torch.Tensor] = []
  all_event_stats: list[torch.Tensor] = []
  with torch.no_grad():
    for batch_x, batch_m, *_ in train_loader:
      _, _, patch_state_stats, patch_event_stats, _ = stats_block(
          batch_x.to(device),
          batch_m.to(device),
      )
      all_state_stats.append(
          patch_state_stats.view(-1, patch_state_stats.shape[-1]).cpu()
      )
      all_event_stats.append(
          patch_event_stats.view(-1, patch_event_stats.shape[-1]).cpu()
      )

  state_tensor = torch.cat(all_state_stats, dim=0)
  event_tensor = torch.cat(all_event_stats, dim=0)
  state_raw = torch.quantile(state_tensor.abs().float(), q=0.99, dim=0)
  event_raw = torch.quantile(event_tensor.abs().float(), q=0.99, dim=0)
  state_scales = (torch.ceil(state_raw / 5.0) * 5.0).clamp_min(5.0)
  event_scales = (torch.ceil(event_raw / 5.0) * 5.0).clamp_min(5.0)
  return state_scales, event_scales


def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    num_training_steps: int,
    warmup_ratio: float,
) -> lr_scheduler.LambdaLR:
  """Creates a linear warmup and cosine decay scheduler."""
  num_warmup_steps = int(num_training_steps * warmup_ratio)

  def _lr_lambda(current_step: int) -> float:
    if current_step < num_warmup_steps:
      return float(current_step) / float(max(1, num_warmup_steps))
    progress = min(
        1.0,
        float(current_step - num_warmup_steps)
        / float(max(1, num_training_steps - num_warmup_steps)),
    )
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

  return lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def get_ema_momentum_schedule(
    current_step: int,
    total_steps: int,
    base_tau: float,
    final_tau: float,
) -> float:
  """Computes the cosine EMA momentum decay at `current_step`."""
  progress = float(current_step) / float(max(1, total_steps))
  return final_tau - (final_tau - base_tau) * 0.5 * (
      1.0 + math.cos(math.pi * progress)
  )


def _partition_trainable_parameters(
    model: model_lib.PhysioCgmModel,
) -> tuple[
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
]:
  """Splits trainable parameters into decay, no-decay, and filter sets."""
  decay_params: list[nn.Parameter] = []
  no_decay_params: list[nn.Parameter] = []
  filter_params: list[nn.Parameter] = []
  for name, param in model.named_parameters():
    if not param.requires_grad:
      continue
    leaf_name = name.split('.')[-1]
    if leaf_name == 'raw_sigma':
      filter_params.append(param)
    elif param.ndim == 1 or 'bias' in name or leaf_name == 'mask_token':
      no_decay_params.append(param)
    else:
      decay_params.append(param)
  return decay_params, no_decay_params, filter_params


def _build_optimizer(
    model: model_lib.PhysioCgmModel,
    resolved_config: config_lib.GlucoFmConfig,
) -> optim.AdamW:
  """Constructs AdamW parameter groups with separate sigma LR and decay.

  Groups: decayed weight matrices, un-decayed 1D parameters/biases/mask token,
  and the Gaussian bandwidth (`raw_sigma`, using `sigma_learning_rate` and
  `sigma_weight_decay`).

  Args:
    model: Model whose trainable parameters are optimized.
    resolved_config: Optimization hyper-parameters.

  Returns:
    Configured `AdamW` optimizer.
  """
  decay_params, no_decay_params, filter_params = (
      _partition_trainable_parameters(model)
  )
  lr = resolved_config.learning_rate
  wd = resolved_config.weight_decay
  param_groups = [
      {'params': decay_params, 'lr': lr, 'weight_decay': wd},
      {'params': no_decay_params, 'lr': lr, 'weight_decay': 0.0},
      {
          'params': filter_params,
          'lr': resolved_config.sigma_learning_rate,
          'weight_decay': resolved_config.sigma_weight_decay,
      },
  ]
  return optim.AdamW(param_groups, betas=resolved_config.adamw_betas)


def _build_fixed_val_masks(
    val_loader: torch_data.DataLoader,
    model: model_lib.PhysioCgmModel,
    torch_device: torch.device,
) -> list[torch.Tensor]:
  """Precomputes deterministic validation patch masks for every batch."""
  fixed_val_masks: list[torch.Tensor] = []
  for batch_x, *_ in val_loader:
    fixed_val_masks.append(
        model.generate_masks(batch_x.size(0), torch_device, VAL_MASK_RATIO)
    )
  return fixed_val_masks


def _build_loaders_and_scales(
    train_dataset: torch_data.Dataset,
    val_dataset: torch_data.Dataset | None,
    resolved_config: config_lib.GlucoFmConfig,
    torch_device: torch.device,
) -> tuple[
    torch_data.DataLoader,
    torch_data.DataLoader | None,
    torch.Tensor,
    torch.Tensor,
]:
  """Builds train/validation DataLoaders and estimates dataset scale factors."""
  batch_size = resolved_config.batch_size
  train_loader = torch_data.DataLoader(
      train_dataset, batch_size=batch_size, shuffle=True
  )
  val_loader: torch_data.DataLoader | None = None
  if val_dataset is not None:
    val_loader = torch_data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )
  stats_block = model_lib.PhysioStatsBlock(resolved_config.patch_size, eps=1e-4)
  state_scales, event_scales = compute_dataset_scale_factors(
      train_loader,
      stats_block,
      torch_device,
  )
  return train_loader, val_loader, state_scales, event_scales


def initialize_pretraining(
    train_dataset: torch_data.Dataset,
    val_dataset: torch_data.Dataset | None = None,
    device: torch.device | str = 'cpu',
    config: config_lib.GlucoFmConfig | None = None,
) -> dict[str, Any]:
  """Initializes DataLoaders, scale factors, model, teacher, and optimizer.

  Args:
    train_dataset: Augmented single-day CGM training dataset.
    val_dataset: Optional unaugmented single-day CGM validation dataset.
    device: Target PyTorch device string or `torch.device`.
    config: Optional `GlucoFmConfig` overriding base defaults.

  Returns:
    Mutable pretraining state mapping consumed by `train_pretraining`.
  """
  resolved_config = config_lib.GlucoFmConfig() if config is None else config
  torch_device = torch.device(device)
  seed_everything(resolved_config.seed)
  train_loader, val_loader, state_scales, event_scales = (
      _build_loaders_and_scales(
          train_dataset, val_dataset, resolved_config, torch_device
      )
  )
  model = model_lib.PhysioCgmModel(
      resolved_config,
      state_scales=state_scales,
      event_scales=event_scales,
  ).to(torch_device)
  criterion = PhysioPretrainingLoss(
      resolved_config.lambda_jepa,
      resolved_config.lambda_kinematic,
      mcr_target_rms=resolved_config.mcr_target_rms,
      mcr_rms_floor=resolved_config.mcr_rms_floor,
  ).to(torch_device)
  optimizer = _build_optimizer(model, resolved_config)
  total_steps = len(train_loader) * resolved_config.epochs
  scheduler = get_cosine_schedule_with_warmup(
      optimizer,
      total_steps,
      resolved_config.warmup_ratio,
  )
  fixed_val_masks = (
      []
      if val_loader is None
      else _build_fixed_val_masks(val_loader, model, torch_device)
  )
  return {
      'model': model,
      'criterion': criterion,
      'optimizer': optimizer,
      'scheduler': scheduler,
      'train_loader': train_loader,
      'val_loader': val_loader,
      'fixed_val_masks': fixed_val_masks,
      'config': resolved_config,
  }


def _update_ema_parameters(
    model: model_lib.PhysioCgmModel,
    current_tau: float,
) -> None:
  """Updates EMA teacher weights toward student weights with decay `current_tau`."""
  with torch.no_grad():
    student_params = (
        [param.data for param in model.context_encoder.parameters()]
        + [param.data for param in model.embedder.parameters()]
        + [param.data for param in model.gaussian_filter.parameters()]
    )
    teacher_params = (
        [param.data for param in model.target_encoder.parameters()]
        + [param.data for param in model.target_embedder.parameters()]
        + [param.data for param in model.target_gaussian_filter.parameters()]
    )
    for teacher_param, student_param in zip(
        teacher_params, student_params, strict=True
    ):
      teacher_param.mul_(current_tau).add_(
          student_param, alpha=1.0 - current_tau
      )


def _step_scaler_and_ema(
    model: model_lib.PhysioCgmModel,
    optimizer: optim.Optimizer,
    scheduler: lr_scheduler.LRScheduler,
    scaler: GradScaler,
    loss: torch.Tensor,
    current_tau: float,
) -> None:
  """Backpropagates scaled loss, clips norms, and steps optimizer and EMA."""
  scaler.scale(loss).backward()
  scaler.unscale_(optimizer)
  torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
  scale_before = scaler.get_scale()
  scaler.step(optimizer)
  scaler.update()
  if scale_before <= scaler.get_scale():
    scheduler.step()
    _update_ema_parameters(model, current_tau)


def _evaluate_batch_loss(
    model: model_lib.PhysioCgmModel,
    criterion: PhysioPretrainingLoss,
    batch_x: torch.Tensor,
    batch_m: torch.Tensor,
    batch_start: torch.Tensor,
    torch_device: torch.device,
    mask_ratio: float | tuple[float, float] | None = None,
    fixed_patch_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Runs autocast forward pass and criterion on a single batch."""
  autocast_ctx = (
      torch.autocast(device_type='cuda', dtype=torch.float16)
      if torch_device.type == 'cuda'
      else contextlib.nullcontext()
  )
  with autocast_ctx:
    outputs = model(
        batch_x,
        batch_m,
        batch_start,
        mask_ratio=mask_ratio,
        fixed_patch_mask=fixed_patch_mask,
    )
    return criterion(
        outputs['predictions'],
        outputs['targets'],
        batch_m,
        outputs['patch_mask'],
        start_idx=batch_start,
    )


def _new_epoch_totals() -> dict[str, float]:
  """Returns zeroed accumulators for `loss`, `jepa`, and `kinematic`."""
  return {'loss': 0.0, 'jepa': 0.0, 'kinematic': 0.0}


def _accumulate_epoch_losses(
    totals: dict[str, float],
    loss: torch.Tensor,
    metrics: Mapping[str, torch.Tensor],
) -> None:
  """Adds one batch's scalar losses into `totals`."""
  totals['loss'] += float(loss.item())
  totals['jepa'] += float(metrics['loss_jepa_unified'].item())
  totals['kinematic'] += float(metrics['loss_kinematic'].item())


def _average_epoch_losses(
    totals: Mapping[str, float],
    num_batches: int,
) -> dict[str, float]:
  """Divides accumulated epoch loss totals by `max(1, num_batches)`."""
  denom = max(1, num_batches)
  return {name: total / denom for name, total in totals.items()}


def _run_train_epoch(
    state: Mapping[str, Any],
    scaler: GradScaler,
    torch_device: torch.device,
    global_step: int,
    total_steps: int,
) -> tuple[dict[str, float], int]:
  """Runs one pretraining epoch and returns mean training losses and step."""
  model: model_lib.PhysioCgmModel = state['model']
  criterion: PhysioPretrainingLoss = state['criterion']
  optimizer: optim.Optimizer = state['optimizer']
  scheduler: lr_scheduler.LRScheduler = state['scheduler']
  train_loader: torch_data.DataLoader = state['train_loader']
  cfg: config_lib.GlucoFmConfig = state['config']
  model.train()
  totals = _new_epoch_totals()

  for batch_x, batch_m, batch_start in train_loader:
    current_tau = get_ema_momentum_schedule(
        global_step,
        total_steps - 1,
        base_tau=cfg.ema_base_tau,
        final_tau=cfg.ema_final_tau,
    )
    optimizer.zero_grad()
    loss, metrics = _evaluate_batch_loss(
        model,
        criterion,
        batch_x.to(torch_device),
        batch_m.to(torch_device),
        batch_start.to(torch_device),
        torch_device,
        mask_ratio=cfg.mask_ratio,
    )
    _step_scaler_and_ema(
        model,
        optimizer,
        scheduler,
        scaler,
        loss,
        current_tau,
    )
    _accumulate_epoch_losses(totals, loss, metrics)
    global_step += 1

  return _average_epoch_losses(totals, len(train_loader)), global_step


def _run_val_epoch(
    state: Mapping[str, Any],
    torch_device: torch.device,
) -> dict[str, float]:
  """Evaluates one validation epoch against `fixed_val_masks`."""
  model: model_lib.PhysioCgmModel = state['model']
  criterion: PhysioPretrainingLoss = state['criterion']
  val_loader: torch_data.DataLoader = state['val_loader']
  fixed_val_masks: list[torch.Tensor] = state['fixed_val_masks']
  model.eval()
  totals = _new_epoch_totals()

  with torch.no_grad():
    for batch_index, (batch_x, batch_m, batch_start) in enumerate(val_loader):
      loss, metrics = _evaluate_batch_loss(
          model,
          criterion,
          batch_x.to(torch_device),
          batch_m.to(torch_device),
          batch_start.to(torch_device),
          torch_device,
          fixed_patch_mask=fixed_val_masks[batch_index],
      )
      _accumulate_epoch_losses(totals, loss, metrics)

  return _average_epoch_losses(totals, len(val_loader))


def _build_history_dataframe(
    history: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
  """Converts epoch history lists into a 1-indexed `epoch` DataFrame."""
  return pd.DataFrame(history).assign(
      epoch=np.arange(1, len(history['train_loss']) + 1)
  )


def _save_history_csv(
    history_df: pd.DataFrame,
    history_csv_path: str | os.PathLike[str],
) -> None:
  """Writes the pretraining metrics DataFrame to a CSV file."""
  path_str = os.fspath(history_csv_path)
  parent = os.path.dirname(path_str)
  if parent:
    os.makedirs(parent, exist_ok=True)
  with open(path_str, 'w', encoding='utf-8') as csv_handle:
    history_df.to_csv(csv_handle, index=False)


def _record_epoch_history(
    history: dict[str, list[float]],
    train_avg: Mapping[str, float],
    val_avg: Mapping[str, float],
    model: model_lib.PhysioCgmModel,
) -> None:
  """Appends one epoch of losses and learned `sigma` values to `history`."""
  history['train_loss'].append(train_avg['loss'])
  history['val_loss'].append(val_avg['loss'])
  history['train_jepa_unified'].append(train_avg['jepa'])
  history['val_jepa_unified'].append(val_avg['jepa'])
  history['train_kinematic'].append(train_avg['kinematic'])
  history['val_kinematic'].append(val_avg['kinematic'])
  history['student_sigma'].append(
      float(model.gaussian_filter.get_sigma().detach().cpu().item())
  )
  history['teacher_sigma'].append(
      float(model.target_gaussian_filter.get_sigma().detach().cpu().item())
  )


_HISTORY_KEYS = (
    'train_loss',
    'val_loss',
    'train_jepa_unified',
    'val_jepa_unified',
    'train_kinematic',
    'val_kinematic',
    'student_sigma',
    'teacher_sigma',
)


def _log_epoch_metrics(
    epoch: int,
    epochs: int,
    elapsed_sec: float,
    train_avg: Mapping[str, float],
    val_avg: Mapping[str, float],
) -> None:
  """Logs epoch duration and mean training/validation losses."""
  if math.isfinite(val_avg['loss']):
    logging.info(
        'Epoch %d/%d (%.1fs) | Train: %.4f | Val: %.4f',
        epoch + 1,
        epochs,
        elapsed_sec,
        train_avg['loss'],
        val_avg['loss'],
    )
  else:
    logging.info(
        'Epoch %d/%d (%.1fs) | Train: %.4f',
        epoch + 1,
        epochs,
        elapsed_sec,
        train_avg['loss'],
    )


def _resolve_output_paths(
    checkpoint_dir: str | os.PathLike[str] | None,
) -> tuple[str | None, str | None, str | None, str | None]:
  """Resolves checkpoint, history, and resume file paths in `checkpoint_dir`."""
  if checkpoint_dir is None:
    return None, None, None, None
  base_dir = os.fspath(checkpoint_dir)
  return (
      os.path.join(base_dir, 'final_checkpoint'),
      os.path.join(base_dir, 'best_val_checkpoint'),
      os.path.join(base_dir, 'training_history.csv'),
      os.path.join(base_dir, 'resume_state.pth'),
  )


def _save_resume_state(
    resume_path: str,
    next_epoch: int,
    global_step: int,
    best_val_loss: float,
    history: dict[str, list[float]],
    model: model_lib.PhysioCgmModel,
    optimizer: optim.Optimizer,
    scheduler: lr_scheduler.LRScheduler,
    scaler: GradScaler,
) -> None:
  """Atomically saves training state to `resume_path`."""
  parent = os.path.dirname(resume_path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  tmp_path = f'{resume_path}.tmp.{os.getpid()}'
  payload = {
      'epoch': next_epoch,
      'global_step': global_step,
      'best_val_loss': best_val_loss,
      'history': history,
      'model': model.state_dict(),
      'optimizer': optimizer.state_dict(),
      'scheduler': scheduler.state_dict(),
      'scaler': scaler.state_dict(),
  }
  with open(tmp_path, 'wb') as out_handle:
    torch.save(payload, out_handle)
  os.replace(tmp_path, resume_path)


def _load_resume_state(
    resume_path: str | None,
    torch_device: torch.device,
    state: Mapping[str, Any],
    scaler: GradScaler,
) -> tuple[int, int, float, dict[str, list[float]]]:
  """Restores training progress from `resume_path` if present."""
  default_history: dict[str, list[float]] = {key: [] for key in _HISTORY_KEYS}
  if not resume_path or not os.path.exists(resume_path):
    return 0, 0, float('inf'), default_history
  try:
    with open(resume_path, 'rb') as in_handle:
      ckpt = torch.load(
          io.BytesIO(in_handle.read()),
          map_location=torch_device,
          weights_only=True,
      )
    state['model'].load_state_dict(ckpt['model'])
    state['optimizer'].load_state_dict(ckpt['optimizer'])
    state['scheduler'].load_state_dict(ckpt['scheduler'])
    scaler.load_state_dict(ckpt['scaler'])
    start_epoch = int(ckpt['epoch'])
    global_step = int(ckpt['global_step'])
    best_val_loss = float(ckpt['best_val_loss'])
    raw_hist = ckpt['history']
    history = {key: list(raw_hist[key]) for key in _HISTORY_KEYS}
    logging.info(
        'Resumed pretraining from %s at epoch %d/%d (step=%d, best_val=%.4f)',
        resume_path,
        start_epoch,
        state['config'].epochs,
        global_step,
        best_val_loss,
    )
    return start_epoch, global_step, best_val_loss, history
  except Exception as exc:
    raise RuntimeError(
        f'Failed to load resume checkpoint {resume_path!r}; delete the '
        'corrupted or incompatible file before restarting.'
    ) from exc


def train_pretraining(
    state: Mapping[str, Any],
    checkpoint_dir: str | os.PathLike[str] | None = None,
    epoch_callback: (
        Callable[
            [
                int,
                model_lib.PhysioCgmModel,
                Mapping[str, float],
                Mapping[str, float],
            ],
            None,
        ]
        | None
    ) = None,
) -> tuple[model_lib.PhysioCgmModel, pd.DataFrame]:
  """Runs the pretraining loop and persists checkpoints in `checkpoint_dir`.

  When `resume_state.pth` exists in `checkpoint_dir`, training resumes from the
  saved epoch, step, optimizer, scheduler, scaler, and loss history (raising
  `RuntimeError` if `resume_state.pth` is unreadable or incompatible). Random
  number generator states are not stored in `resume_state.pth`; a resumed run
  re-seeds from `GlucoFmConfig.seed` plus the restored `start_epoch`.

  Args:
    state: Mutable pretraining state mapping returned by
      `initialize_pretraining`.
    checkpoint_dir: Optional directory where checkpoints,
      `training_history.csv`, and `resume_state.pth` are saved.
    epoch_callback: Optional callback `(epoch, model, train_avg, val_avg)` run
      at the end of each epoch.

  Returns:
    Tuple `(trained_model, history_df)`.
  """
  resolved_final, resolved_best, resolved_history, resume_path = (
      _resolve_output_paths(checkpoint_dir)
  )
  model: model_lib.PhysioCgmModel = state['model']
  torch_device = next(model.parameters()).device
  resolved_config: config_lib.GlucoFmConfig = state['config']
  epochs: int = resolved_config.epochs
  total_steps = len(state['train_loader']) * epochs
  scaler = GradScaler('cuda', enabled=torch_device.type == 'cuda')
  start_epoch, global_step, best_val_loss, history = _load_resume_state(
      resume_path, torch_device, state, scaler
  )
  if start_epoch > 0:
    seed_everything(resolved_config.seed + start_epoch)

  has_val_loader = state.get('val_loader') is not None
  nan_val_avg = {
      'loss': float('nan'),
      'jepa': float('nan'),
      'kinematic': float('nan'),
  }
  for epoch in range(start_epoch, epochs):
    start_time = time.time()
    train_avg, global_step = _run_train_epoch(
        state,
        scaler,
        torch_device,
        global_step,
        total_steps,
    )
    val_avg = (
        _run_val_epoch(state, torch_device) if has_val_loader else nan_val_avg
    )
    _log_epoch_metrics(
        epoch, epochs, time.time() - start_time, train_avg, val_avg
    )
    _record_epoch_history(history, train_avg, val_avg, model)
    if val_avg['loss'] < best_val_loss:
      best_val_loss = val_avg['loss']
      if resolved_best:
        embeddings.save_weights(
            model.state_dict(), resolved_best, config=resolved_config
        )
    if epoch_callback is not None:
      epoch_callback(epoch + 1, model, train_avg, val_avg)
    if resolved_history:
      _save_history_csv(_build_history_dataframe(history), resolved_history)
    if resume_path is not None:
      _save_resume_state(
          resume_path,
          epoch + 1,
          global_step,
          best_val_loss,
          history,
          model,
          state['optimizer'],
          state['scheduler'],
          scaler,
      )

  history_df = _build_history_dataframe(history)
  if resolved_final:
    embeddings.save_weights(
        model.state_dict(), resolved_final, config=resolved_config
    )
  if resolved_history and start_epoch >= epochs:
    _save_history_csv(history_df, resolved_history)
  return model, history_df


def _resolve_cgm_table(source: TableInput, field: str) -> pd.DataFrame:
  """Resolves and validates one or more single-day CGM window tables."""
  if isinstance(source, pd.DataFrame):
    data_lib.validate_cgm_window_table(source, field=field)
    return source
  if isinstance(source, (str, os.PathLike)):
    return data_lib.read_cgm_frame(source, field=field)
  if not isinstance(source, Sequence) or isinstance(source, (bytes, str)):
    raise ValueError(
        f'{field} must be a Parquet file path, a DataFrame, or a non-empty '
        'sequence of paths/DataFrames.'
    )
  items = list(source)
  if not items:
    raise ValueError(f'{field} must not be empty.')
  frames: list[pd.DataFrame] = []
  for idx, item in enumerate(items):
    item_label = f'{field}[{idx}]'
    if isinstance(item, pd.DataFrame):
      data_lib.validate_cgm_window_table(item, field=item_label)
      frames.append(item)
    else:
      frames.append(data_lib.read_cgm_frame(item, field=item_label))
  return pd.concat(frames, ignore_index=True)


def pretrain_from_tables(
    train_data: TableInput,
    *,
    val_data: TableInput | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    device: torch.device | str = 'cpu',
    config: config_lib.GlucoFmConfig | None = None,
    epoch_callback: (
        Callable[
            [
                int,
                model_lib.PhysioCgmModel,
                Mapping[str, float],
                Mapping[str, float],
            ],
            None,
        ]
        | None
    ) = None,
) -> tuple[model_lib.PhysioCgmModel, pd.DataFrame]:
  """Pretrains GlucoFM on single-day CGM window tables.

  When `output_dir` is provided, saves Hugging Face encoder checkpoint
  directories (`model.safetensors` and `config.json`) in `final_checkpoint/` and
  (when `val_data` is given) `best_val_checkpoint/`, alongside
  `training_history.csv` and `resume_state.pth`, for loading with
  `embeddings.load_pretrained_model` and
  `embeddings.GlucoFmEmbedder.from_checkpoint`.

  Args:
    train_data: Training Parquet path, DataFrame, or sequence of paths /
      DataFrames containing `Timestamp_List` and `Glucose_List`.
    val_data: Optional validation Parquet path, DataFrame, or sequence of paths
      / DataFrames.
    output_dir: Optional directory path where checkpoints,
      `training_history.csv`, and `resume_state.pth` are written.
    device: Target PyTorch device string or `torch.device` (for example, `'cpu'`
      or `'cuda'`).
    config: Optional `GlucoFmConfig` overriding base model, optimization, and
      augmentation hyperparameters.
    epoch_callback: Optional end-of-epoch callback `(epoch, model, train_avg,
      val_avg)`.

  Returns:
    Tuple `(trained_model, history_df)`.
  """
  resolved_config = config_lib.GlucoFmConfig() if config is None else config
  train_frame = _resolve_cgm_table(train_data, field='train_data')
  train_dataset = data_lib.CgmListTrainDataset(
      train_frame, config=resolved_config
  )
  val_dataset: torch_data.Dataset | None = None
  if val_data is not None:
    val_frame = _resolve_cgm_table(val_data, field='val_data')
    val_dataset = data_lib.CgmListValDataset(val_frame)

  state = initialize_pretraining(
      train_dataset=train_dataset,
      val_dataset=val_dataset,
      device=device,
      config=resolved_config,
  )
  return train_pretraining(
      state=state,
      checkpoint_dir=output_dir,
      epoch_callback=epoch_callback,
  )
