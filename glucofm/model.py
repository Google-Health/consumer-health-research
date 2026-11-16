# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Two-stream GlucoFM architecture with causal Gaussian decomposition.

This module implements the neural network components of GlucoFM:
  - `PhysioStatsBlock`: Masked within-window Z-score standardization, bounded
    lookback rate-of-change (RoC) kinetics, and hourly State/Event summary
    statistics.
  - `LearnableGaussianFilter`: Causal 37-point mask-normalized Gaussian filter
    with learnable bandwidth sigma in `[2, 12]` 5-minute steps.
  - `PhysioUnifiedEmbedder`: Dual 64D State/Event hourly token generators fused
    into 128D tokens with circular time-of-day embeddings.
  - `SharedContextEncoder` & `SharedPredictor`: Transformer encoder/predictor
    blocks for Masked Contextual Representation (MCR) and window embedding
    extraction.
  - `GlucoFmEncoder`: Online encoder (`mask_token`, `gaussian_filter`,
    `embedder`, and `context_encoder`) for frozen window embedding extraction.
  - `PhysioCgmModel`: Complete `GlucoFmEncoder` subclass that adds the EMA
    teacher, `SharedPredictor`, and Temporal Dynamics heads for self-supervised
    pretraining.
"""

import copy
import dataclasses
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
  from . import config as config_lib
else:
  import config as config_lib

_FILTER_SUPPORT_EPS: float = 1e-4
_FILTER_KERNEL_EPS: float = 1e-5
_MIN_SIGMA: float = 2.0
_FILTER_TRUNCATE: float = 3.0
_MAX_ROC_BACKOFF: int = 9
_STATS_IN_FEATURES: int = 2
_STATE_DATA_DIM: int = 64
_STATE_DIFF_DIM: int = 16
_STATE_STATS_DIM: int = 48
_EVENT_DATA_DIM: int = 48
_EVENT_DIFF_DIM: int = 48
_EVENT_STATS_DIM: int = 32
_DEFAULT_STATE_SCALES: tuple[float, float] = (280.0, 40.0)
_DEFAULT_EVENT_SCALES: tuple[float, float] = (10.0, 15.0)
_ROPE_BASE: float = 300.0
_NUM_PATCHES: int = config_lib.POINTS_PER_WINDOW // config_lib.PATCH_SIZE


def _init_linear_xavier(module: nn.Module) -> None:
  """Initializes `nn.Linear` submodules with Xavier-normal weights and zero bias."""
  for submod in module.modules():
    if isinstance(submod, nn.Linear):
      nn.init.xavier_normal_(submod.weight)
      if submod.bias is not None:
        nn.init.zeros_(submod.bias)


class PhysioStatsBlock(nn.Module):
  """Computes normalized CGM signals and per-patch physiological statistics."""

  def __init__(
      self,
      patch_size: int,
      *,
      eps: float,
  ) -> None:
    """Initializes the instance.

    Args:
      patch_size: Number of 5-minute points per hourly patch (12).
      eps: Numerical stability epsilon for standard deviations and divisions.
    """
    super().__init__()
    self.eps = eps
    self.patch_size = patch_size

  def _compute_roc_kinetics(
      self,
      x_flat: torch.Tensor,
      mask_flat: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes glucose rate-of-change using the nearest valid prior point."""
    roc_flat = torch.zeros_like(x_flat)
    roc_mask_flat = torch.zeros_like(mask_flat)
    for step in range(1, _MAX_ROC_BACKOFF + 1):
      step_valid_mask = (
          mask_flat[:, step:]
          * mask_flat[:, :-step]
          * (roc_mask_flat[:, step:] < 0.5).float()
      )
      roc_flat[:, step:] = torch.where(
          step_valid_mask.bool(),
          (x_flat[:, step:] - x_flat[:, :-step]) / float(step),
          roc_flat[:, step:],
      )
      roc_mask_flat[:, step:] += step_valid_mask
    roc_mask_flat = roc_mask_flat.clamp(max=1.0)
    return roc_flat * roc_mask_flat, roc_mask_flat

  def _extract_2d_stats(
      self,
      values_patch: torch.Tensor,
      mask_patch: torch.Tensor,
  ) -> torch.Tensor:
    """Computes per-patch mean and standard deviation over valid points."""
    counts = mask_patch.sum(dim=-1).clamp_min(1.0)
    is_valid = (mask_patch.sum(dim=-1) > 0).float()
    patch_mean = (values_patch * mask_patch).sum(dim=-1) / counts
    variance = (
        (values_patch - patch_mean.unsqueeze(-1)) ** 2 * mask_patch
    ).sum(dim=-1) / counts
    patch_std = torch.sqrt(variance + self.eps)
    patch_stats = torch.stack([patch_mean, patch_std], dim=-1)
    return patch_stats * is_valid.unsqueeze(-1)

  def _compute_window_zscore(
      self,
      glucose_float: torch.Tensor,
      mask_float: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes masked within-window Z-score normalized glucose and stats."""
    valid_counts = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    window_mean = (glucose_float * mask_float).sum(
        dim=1, keepdim=True
    ) / valid_counts
    variance_numerator = (glucose_float - window_mean) ** 2 * mask_float
    window_std = torch.sqrt(
        variance_numerator.sum(dim=1, keepdim=True) / valid_counts + self.eps
    )
    normalized = (
        (glucose_float - window_mean) / (window_std + self.eps)
    ) * mask_float
    window_stats = torch.cat(
        [window_mean.squeeze(1), window_std.squeeze(1)], dim=-1
    )
    return normalized, window_stats

  def forward(
      self,
      x: torch.Tensor,
      obs_mask: torch.Tensor,
  ) -> tuple[
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
  ]:
    """Computes normalized glucose, window stats, patch stats, and RoC.

    Args:
      x: Raw glucose `[batch, seq_len, 1]` in mg/dL (zero where unobserved).
      obs_mask: Observation mask `[batch, seq_len, 1]`.

    Returns:
      Tuple `(x_norm, norm_stats, state_stats, event_stats, roc_patches)`.
    """
    batch_size, seq_len, _ = x.shape
    num_patches = seq_len // self.patch_size
    patch_shape = (batch_size, num_patches, self.patch_size)
    mask_float = obs_mask.float()
    glucose_float = torch.where(
        mask_float > 0,
        x.float(),
        torch.zeros_like(x, dtype=torch.float32),
    )
    glucose_flat = glucose_float.squeeze(-1)
    glucose_patches = glucose_flat.view(patch_shape)
    mask_patches = mask_float.squeeze(-1).view(patch_shape)

    x_norm, norm_stats = self._compute_window_zscore(glucose_float, mask_float)
    roc_flat, roc_mask_flat = self._compute_roc_kinetics(
        glucose_flat, mask_float.squeeze(-1)
    )
    roc_patches = roc_flat.view(patch_shape)
    roc_mask_patches = roc_mask_flat.view(patch_shape)
    state_stats = self._extract_2d_stats(glucose_patches, mask_patches)
    event_stats = self._extract_2d_stats(roc_patches, roc_mask_patches)
    return x_norm, norm_stats, state_stats, event_stats, roc_patches


class LearnableGaussianFilter(nn.Module):
  """Causal mask-normalized Gaussian filter with learnable bandwidth sigma."""

  def __init__(
      self,
      init_sigma: float,
      max_sigma: float,
  ) -> None:
    """Initializes the causal Gaussian filter."""
    super().__init__()
    self.max_sigma = float(max_sigma)
    self.kernel_size = int(math.ceil(_FILTER_TRUNCATE * self.max_sigma)) + 1
    init_ratio = (float(init_sigma) - _MIN_SIGMA) / (
        self.max_sigma - _MIN_SIGMA
    )
    init_ratio = min(max(init_ratio, 1e-4), 1.0 - 1e-4)
    init_logit = math.log(init_ratio / (1.0 - init_ratio))
    self.raw_sigma = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
    grid = (
        self.kernel_size
        - 1
        - torch.arange(self.kernel_size, dtype=torch.float32)
    )
    self.causal_grid: torch.Tensor
    self.register_buffer('causal_grid', grid)

  def get_sigma(self) -> torch.Tensor:
    """Maps `raw_sigma` into `[_MIN_SIGMA, max_sigma]` via sigmoid."""
    ratio = torch.sigmoid(self.raw_sigma)
    return ratio * (self.max_sigma - _MIN_SIGMA) + _MIN_SIGMA

  def _build_kernel(
      self,
      sigma: torch.Tensor,
      dtype: torch.dtype,
      device: torch.device,
  ) -> torch.Tensor:
    """Constructs normalized causal Gaussian kernel `[1, 1, kernel_size]`."""
    grid: torch.Tensor = self.causal_grid.to(device=device, dtype=dtype)
    kernel = torch.exp(-(grid**2) / (2.0 * sigma**2))
    kernel = kernel / (kernel.sum() + _FILTER_KERNEL_EPS)
    return kernel.view(1, 1, -1)

  def _convolve_masked(
      self,
      x_padded: torch.Tensor,
      mask_padded: torch.Tensor,
      kernel: torch.Tensor,
  ) -> torch.Tensor:
    """Applies mask-normalized causal 1D convolution with `kernel`."""
    numerator = F.conv1d(x_padded, kernel, padding=0)
    denominator = F.conv1d(mask_padded, kernel, padding=0)
    is_safe = denominator > _FILTER_SUPPORT_EPS
    safe_den = torch.where(is_safe, denominator, torch.ones_like(denominator))
    safe_trend = numerator / safe_den
    return torch.where(is_safe, safe_trend, torch.zeros_like(safe_trend))

  def forward(
      self,
      x_norm: torch.Tensor,
      mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Decomposes normalized glucose into causal Gaussian trend and residual.

    Args:
      x_norm: Normalized glucose `[batch, seq_len, 1]`.
      mask: Observation mask `[batch, seq_len, 1]` used to normalize the kernel
        so that unobserved steps do not contribute to the trend.

    Returns:
      Tuple `(trend, residual)` of `[batch, seq_len, 1]` tensors.
    """
    x_norm = x_norm.float()
    mask = mask.float().clamp(min=0.0, max=1.0)
    _, _, channels = x_norm.shape
    if channels != 1:
      raise ValueError(f'Expected input channel dim = 1, got {channels}.')
    x_in = x_norm.permute(0, 2, 1)
    mask_in = mask.permute(0, 2, 1)
    sigma = self.get_sigma()
    kernel = self._build_kernel(
        sigma=sigma, dtype=x_in.dtype, device=x_in.device
    )
    pad_left = self.kernel_size - 1
    x_padded = F.pad(x_in * mask_in, (pad_left, 0), mode='constant', value=0.0)
    mask_padded = F.pad(mask_in, (pad_left, 0), mode='constant', value=0.0)
    trends = self._convolve_masked(x_padded, mask_padded, kernel)
    trend = trends.permute(0, 2, 1)
    residual = (x_norm - trend) * mask
    return trend, residual


class CircularTimeEmbedding(nn.Module):
  """Projects patch start indices into learnable circular time embeddings."""

  def __init__(
      self,
      d_model: int,
      grid_size: int,
      proj_init_std: float,
  ) -> None:
    """Initializes the instance.

    Args:
      d_model: Output token embedding dimension.
      grid_size: Total number of 5-minute steps in one circadian period (288).
      proj_init_std: Truncated-normal std of the linear projector weights.
    """
    super().__init__()
    self.grid_size = grid_size
    self.projector = nn.Linear(2, d_model)
    nn.init.trunc_normal_(self.projector.weight, std=proj_init_std)
    nn.init.constant_(self.projector.bias, 0)

  def forward(self, time_indices: torch.Tensor) -> torch.Tensor:
    """Maps 5-minute grid indices `[batch, num_patches]` to `[batch, P, D]`."""
    theta = 2.0 * math.pi * time_indices.float() / self.grid_size
    circular_coords = torch.cat(
        [torch.sin(theta).unsqueeze(-1), torch.cos(theta).unsqueeze(-1)],
        dim=-1,
    )
    return self.projector(circular_coords)


class ScalarStatsEncoder(nn.Module):
  """Encodes per-patch summary statistics into stream token features."""

  def __init__(
      self,
      scale_factors: torch.Tensor,
      out_dim: int,
      dropout: float,
  ) -> None:
    """Initializes the instance."""
    super().__init__()
    self.register_buffer('scale_factors', scale_factors)
    hidden_dim = out_dim * 2
    self.encoder = nn.Sequential(
        nn.Linear(_STATS_IN_FEATURES, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )
    _init_linear_xavier(self.encoder)

  def forward(self, patch_stats: torch.Tensor) -> torch.Tensor:
    """Encodes `[batch, num_patches, 2]` summary statistics."""
    scales: torch.Tensor = self.scale_factors
    scaled_stats = patch_stats / (scales.view(1, 1, -1) + 1e-4)
    return self.encoder(scaled_stats)


class Conv1dExtractor(nn.Module):
  """Extracts local temporal features from within-patch waveforms."""

  def __init__(
      self,
      out_channels: int,
      kernel_size: int,
  ) -> None:
    """Initializes the instance.

    Args:
      out_channels: Number of convolution output channels.
      kernel_size: Convolution kernel size.
    """
    super().__init__()
    self.conv = nn.Conv1d(
        in_channels=1,
        out_channels=out_channels,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
    )
    self.ln = nn.LayerNorm(out_channels)
    self.act = nn.GELU()

  def forward(self, x_patch: torch.Tensor) -> torch.Tensor:
    """Pools `[batch, num_patches, patch_len]` to `[batch, P, out_channels]`."""
    batch_size, num_patches, patch_len = x_patch.shape
    x_flat = x_patch.contiguous().view(batch_size * num_patches, 1, patch_len)
    conv_raw = self.conv(x_flat)
    feats = self.ln(conv_raw.transpose(1, 2)).transpose(1, 2)
    act_feats = self.act(feats)
    pooled = act_feats.mean(dim=-1)
    return pooled.view(batch_size, num_patches, -1)


class StreamTokenGenerator(nn.Module):
  """Generates stream-specific hourly tokens from waveform, diff, and stats."""

  def __init__(
      self,
      data_dim: int,
      diff_dim: int,
      stats_dim: int,
      out_dim: int,
      stats_encoder: nn.Module,
      kernel_size: int,
      dropout: float,
  ) -> None:
    """Initializes the instance."""
    super().__init__()
    self.data_extractor = Conv1dExtractor(
        out_channels=data_dim,
        kernel_size=kernel_size,
    )
    self.stats_encoder = stats_encoder
    self.diff_extractor = Conv1dExtractor(
        out_channels=diff_dim,
        kernel_size=kernel_size,
    )
    total_dim = data_dim + diff_dim + stats_dim
    self.projector = nn.Sequential(
        nn.Linear(total_dim, out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(out_dim, out_dim),
    )
    _init_linear_xavier(self.projector)

  def forward(
      self,
      data_patch: torch.Tensor,
      stats_patch: torch.Tensor,
      diff_patch: torch.Tensor,
  ) -> torch.Tensor:
    """Generates `[batch, num_patches, out_dim]` stream token features."""
    h_data = self.data_extractor(data_patch)
    h_stat = self.stats_encoder(stats_patch)
    h_diff = self.diff_extractor(diff_patch)
    hidden = torch.cat([h_data, h_diff, h_stat], dim=-1)
    return self.projector(hidden)


class PhysioUnifiedEmbedder(nn.Module):
  """Fuses physiological State and Event tokens into hourly embeddings."""

  def __init__(
      self,
      patch_size: int,
      d_model: int,
      seq_len: int,
      dropout: float,
      state_scales: torch.Tensor | None,
      event_scales: torch.Tensor | None,
      time_gate_init: float,
      time_proj_init_std: float,
      event_kernel_size: int,
      state_kernel_size: int,
  ) -> None:
    """Initializes the instance."""
    super().__init__()
    self.patch_size = patch_size
    self.seq_len = seq_len
    self.num_patches = seq_len // patch_size

    self.state_token_generator, self.event_token_generator = (
        self._build_stream_generators(
            branch_d_model=d_model // 2,
            state_scales=state_scales,
            event_scales=event_scales,
            state_kernel_size=state_kernel_size,
            event_kernel_size=event_kernel_size,
            dropout=dropout,
        )
    )
    self.final_mixer = nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model, d_model),
    )
    self.time_gate = nn.Parameter(torch.full((d_model,), float(time_gate_init)))
    self.time_encoder = CircularTimeEmbedding(
        d_model=d_model,
        grid_size=seq_len,
        proj_init_std=time_proj_init_std,
    )
    self.register_buffer('base_indices', torch.arange(0, seq_len, patch_size))
    _init_linear_xavier(self.final_mixer)

  def _build_stream_generators(
      self,
      *,
      branch_d_model: int,
      state_scales: torch.Tensor | None,
      event_scales: torch.Tensor | None,
      state_kernel_size: int,
      event_kernel_size: int,
      dropout: float,
  ) -> tuple[StreamTokenGenerator, StreamTokenGenerator]:
    """Constructs State and Event hourly stream token generators."""
    resolved_state_scales = (
        torch.tensor(_DEFAULT_STATE_SCALES)
        if state_scales is None
        else state_scales
    )
    state_stats_encoder = ScalarStatsEncoder(
        scale_factors=resolved_state_scales,
        out_dim=_STATE_STATS_DIM,
        dropout=dropout,
    )
    state_generator = StreamTokenGenerator(
        data_dim=_STATE_DATA_DIM,
        diff_dim=_STATE_DIFF_DIM,
        stats_dim=_STATE_STATS_DIM,
        out_dim=branch_d_model,
        stats_encoder=state_stats_encoder,
        kernel_size=state_kernel_size,
        dropout=dropout,
    )
    resolved_event_scales = (
        torch.tensor(_DEFAULT_EVENT_SCALES)
        if event_scales is None
        else event_scales
    )
    event_stats_encoder = ScalarStatsEncoder(
        scale_factors=resolved_event_scales,
        out_dim=_EVENT_STATS_DIM,
        dropout=dropout,
    )
    event_generator = StreamTokenGenerator(
        data_dim=_EVENT_DATA_DIM,
        diff_dim=_EVENT_DIFF_DIM,
        stats_dim=_EVENT_STATS_DIM,
        out_dim=branch_d_model,
        stats_encoder=event_stats_encoder,
        kernel_size=event_kernel_size,
        dropout=dropout,
    )
    return state_generator, event_generator

  def forward(
      self,
      state_trend: torch.Tensor,
      event_residual: torch.Tensor,
      event_roc_p: torch.Tensor,
      patch_state_stats: torch.Tensor,
      patch_event_stats: torch.Tensor,
      start_idx: torch.Tensor,
      obs_mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuses State and Event inputs into `[batch, 24, d_model]` tokens.

    Args:
      state_trend: Causal Gaussian trend `[batch, seq_len, 1]`.
      event_residual: Residual (signal minus trend) `[batch, seq_len, 1]`.
      event_roc_p: Normalized rate of change per patch `[batch, 24, 12]`.
      patch_state_stats: Per-patch glucose mean/std `[batch, 24, 2]`.
      patch_event_stats: Per-patch RoC mean/std `[batch, 24, 2]`.
      start_idx: 5-minute grid index of slot 0 within the day `[batch]`.
      obs_mask: Step-level observation mask `[batch, 24, 12]`.

    Returns:
      Tuple `(fused_tokens, pos_time, state_tokens, event_tokens)` where
      `pos_time` is the gated circular time-of-day embedding.
    """
    batch_size = state_trend.shape[0]
    patch_shape = (batch_size, self.num_patches, self.patch_size)
    trend_1d = state_trend.squeeze(-1)
    state_data_patches = trend_1d.view(patch_shape)
    event_data_patches = event_residual.squeeze(-1).view(patch_shape)
    event_diff_patches = event_roc_p.view(patch_shape)
    state_diff_patches = F.pad(
        torch.diff(state_data_patches, dim=-1), (1, 0), value=0.0
    )
    resolved_obs_mask = obs_mask.view(patch_shape)
    valid_diff = resolved_obs_mask[:, :, 1:] * resolved_obs_mask[:, :, :-1]
    state_diff_patches = state_diff_patches * F.pad(
        valid_diff, (1, 0), value=0.0
    )

    state_tokens = self.state_token_generator(
        data_patch=state_data_patches,
        diff_patch=state_diff_patches,
        stats_patch=patch_state_stats,
    )
    event_tokens = self.event_token_generator(
        data_patch=event_data_patches,
        diff_patch=event_diff_patches,
        stats_patch=patch_event_stats,
    )
    z_cat = torch.cat([state_tokens, event_tokens], dim=-1)
    x_out = self.final_mixer(z_cat)

    base_buf: torch.Tensor = self.base_indices
    abs_time_indices = (
        base_buf.unsqueeze(0) + start_idx.unsqueeze(1)
    ) % self.seq_len
    pos_time = self.time_gate * self.time_encoder(abs_time_indices)
    return x_out, pos_time, state_tokens, event_tokens


def _apply_rope_1d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
  """Rotates `[batch, heads, seq_len, head_dim]` queries or keys with RoPE."""
  x_even = x[..., 0::2]
  x_odd = x[..., 1::2]
  rot_even = x_even * cos - x_odd * sin
  rot_odd = x_even * sin + x_odd * cos
  return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


class SharedContextLayer(nn.Module):
  """Pre-LN Transformer encoder layer with rotary multi-head self-attention."""

  def __init__(
      self,
      d_model: int,
      n_heads: int,
      d_ff: int,
      dropout: float,
  ) -> None:
    """Initializes the instance.

    Args:
      d_model: Token width.
      n_heads: Number of attention heads.
      d_ff: Feed-forward hidden width.
      dropout: Dropout rate on residual branches.
    """
    super().__init__()
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.norm1 = nn.LayerNorm(d_model)
    self.self_attn = nn.MultiheadAttention(
        d_model, n_heads, batch_first=True, dropout=0.0
    )
    self.dropout_attn = nn.Dropout(dropout)
    self.norm2 = nn.LayerNorm(d_model)
    self.ffn = nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )
    self._rope_cos: torch.Tensor
    self._rope_sin: torch.Tensor
    positions = torch.arange(_NUM_PATCHES, dtype=torch.float32)
    inv_freq = 1.0 / (
        _ROPE_BASE
        ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float32)
            / float(self.head_dim)
        )
    )
    angles = torch.outer(positions, inv_freq)
    self.register_buffer(
        '_rope_cos', angles.cos()[None, None, :, :], persistent=False
    )
    self.register_buffer(
        '_rope_sin', angles.sin()[None, None, :, :], persistent=False
    )

  def _rope_self_attention(
      self,
      x_norm: torch.Tensor,
      key_padding_mask: torch.Tensor | None,
  ) -> torch.Tensor:
    """Computes multi-head self-attention with 1D RoPE on queries and keys."""
    batch_size, seq_len, _ = x_norm.shape
    in_proj_weight = self.self_attn.in_proj_weight
    if in_proj_weight is None:
      raise RuntimeError('Expected combined in_proj_weight in self_attn.')
    qkv = F.linear(x_norm, in_proj_weight, self.self_attn.in_proj_bias)
    qkv = qkv.view(batch_size, seq_len, 3, self.n_heads, self.head_dim)
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    cos = self._rope_cos[:, :, :seq_len, :].to(dtype=v.dtype)
    sin = self._rope_sin[:, :, :seq_len, :].to(dtype=v.dtype)
    q = _apply_rope_1d(q, cos, sin)
    k = _apply_rope_1d(k, cos, sin)
    attn_mask: torch.Tensor | None = None
    if key_padding_mask is not None:
      attn_mask = (~key_padding_mask.bool())[:, None, None, :]
    attn_out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0
    )
    attn_merged = (
        attn_out.transpose(1, 2)
        .contiguous()
        .view(batch_size, seq_len, self.d_model)
    )
    return self.self_attn.out_proj(attn_merged)

  def forward(
      self,
      x: torch.Tensor,
      key_padding_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Applies rotary self-attention and feed-forward residual connections."""
    x_norm = self.norm1(x)
    attn_out = self._rope_self_attention(x_norm, key_padding_mask)
    hidden = x + self.dropout_attn(attn_out)
    return hidden + self.ffn(self.norm2(hidden))


def _init_transformer_module(module: nn.Module) -> None:
  """Initializes Linear and LayerNorm submodules of Transformer blocks."""
  if isinstance(module, nn.Linear):
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
      nn.init.zeros_(module.bias)
  elif isinstance(module, nn.LayerNorm):
    nn.init.ones_(module.weight)
    nn.init.zeros_(module.bias)


class SharedContextEncoder(nn.Module):
  """Stacks shared Transformer context layers for hourly patch tokens."""

  def __init__(
      self,
      num_layers: int,
      d_model: int,
      n_heads: int,
      d_ff: int,
      dropout: float,
  ) -> None:
    """Initializes the instance."""
    super().__init__()
    self.pos_drop = nn.Dropout(dropout)
    self.layers = nn.ModuleList([
        SharedContextLayer(
            d_model,
            n_heads,
            d_ff,
            dropout,
        )
        for _ in range(num_layers)
    ])
    self.final_norm = nn.LayerNorm(d_model)
    self.apply(_init_transformer_module)

  def forward(
      self,
      x_fused: torch.Tensor,
      pos_time: torch.Tensor,
      patch_mask: torch.Tensor,
  ) -> torch.Tensor:
    """Encodes hourly patch tokens `[batch, 24, d_model]`.

    Args:
      x_fused: Fused hourly tokens (masked positions already replaced by the
        mask token) `[batch, 24, d_model]`.
      pos_time: Gated circular time-of-day embedding `[batch, 24, d_model]`.
      patch_mask: Boolean `[batch, 24]` marking blind patches (masked or
        physically empty). These patches are excluded as attention keys unless
        every patch of a window is blind.

    Returns:
      Normalized encoder output `[batch, 24, d_model]`.
    """
    tokens = self.pos_drop(x_fused + pos_time)
    key_mask = patch_mask & (~patch_mask.all(dim=-1, keepdim=True))
    layer_outputs: list[torch.Tensor] = []
    for layer in self.layers:
      tokens = layer(tokens, key_padding_mask=key_mask)
      layer_outputs.append(tokens)
    tokens = torch.stack(layer_outputs, dim=0).mean(dim=0)
    return self.final_norm(tokens)


class SharedPredictor(nn.Module):
  """Predicts target hourly patch latents from encoded context tokens."""

  def __init__(
      self,
      num_layers: int,
      d_model: int,
      n_heads: int,
      d_ff: int,
      dropout: float,
  ) -> None:
    """Initializes the instance."""
    super().__init__()
    self.predictor_embed = nn.Linear(d_model, d_model)
    self.pos_drop = nn.Dropout(dropout)
    self.layers = nn.ModuleList([
        SharedContextLayer(
            d_model,
            n_heads,
            d_ff,
            dropout,
        )
        for _ in range(num_layers)
    ])
    self.final_norm = nn.LayerNorm(d_model)
    self.head_unified = nn.Linear(d_model, d_model)
    self.apply(_init_transformer_module)

  def forward(
      self,
      x_full: torch.Tensor,
      pos_time: torch.Tensor,
  ) -> torch.Tensor:
    """Predicts target latents `[batch, 24, d_model]` for every patch."""
    full_seq = self.predictor_embed(x_full) + pos_time.to(x_full.dtype)
    full_seq = self.pos_drop(full_seq)
    for layer in self.layers:
      full_seq = layer(full_seq)
    return self.head_unified(self.final_norm(full_seq))


@dataclasses.dataclass(frozen=True)
class _ContextTokenBundle:
  """Named container for embedded student tokens and masking metadata."""

  context_fused: torch.Tensor
  pos_time_context: torch.Tensor
  ctx_z_s: torch.Tensor
  ctx_z_e: torch.Tensor
  full_patch_mask: torch.Tensor
  hw_missing_mask: torch.Tensor
  ultimate_blind_mask: torch.Tensor


@dataclasses.dataclass(frozen=True)
class _EncodedBranches:
  """Named container for encoded student and teacher latents and states."""

  context_latents: torch.Tensor
  target_latents: torch.Tensor
  act_mask: torch.Tensor
  pos_time_context: torch.Tensor
  ctx_z_s: torch.Tensor
  ctx_z_e: torch.Tensor
  tgt_z_s: torch.Tensor
  tgt_z_e: torch.Tensor


ENCODER_STATE_ALLOWLIST: tuple[str, ...] = (
    'mask_token',
    'gaussian_filter.',
    'embedder.',
    'context_encoder.',
)
PRETRAINING_ONLY_PREFIXES: tuple[str, ...] = (
    'target_embedder.',
    'target_gaussian_filter.',
    'target_encoder.',
    'predictor.',
    'kinematic_state_head.',
    'kinematic_event_head.',
)


class GlucoFmEncoder(nn.Module):
  """Online GlucoFM encoder (`mask_token`, Gaussian filter, embedder, encoder)."""

  def __init__(
      self,
      config: config_lib.GlucoFmConfig | None = None,
      *,
      state_scales: torch.Tensor | None = None,
      event_scales: torch.Tensor | None = None,
  ) -> None:
    """Initializes the online encoder components.

    Args:
      config: Optional `GlucoFmConfig` instance; defaults to `GlucoFmConfig()`
        when `None`.
      state_scales: Optional `[2]` normalization scales of the State statistics
        (defaults to `_DEFAULT_STATE_SCALES`).
      event_scales: Optional `[2]` normalization scales of the Event statistics
        (defaults to `_DEFAULT_EVENT_SCALES`).
    """
    super().__init__()
    cfg = config_lib.GlucoFmConfig() if config is None else config
    self.patch_size = cfg.patch_size
    self.num_patches = cfg.seq_len // cfg.patch_size
    self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
    nn.init.trunc_normal_(self.mask_token, std=0.02)
    self.stats_block = PhysioStatsBlock(cfg.patch_size, eps=1e-5)
    self.gaussian_filter = LearnableGaussianFilter(
        init_sigma=cfg.init_sigma,
        max_sigma=cfg.max_sigma,
    )
    self.embedder = PhysioUnifiedEmbedder(
        patch_size=cfg.patch_size,
        d_model=cfg.d_model,
        seq_len=cfg.seq_len,
        dropout=cfg.dropout,
        state_scales=state_scales,
        event_scales=event_scales,
        time_gate_init=cfg.time_gate_init,
        time_proj_init_std=cfg.time_proj_init_std,
        event_kernel_size=cfg.event_kernel_size,
        state_kernel_size=cfg.state_kernel_size,
    )
    self.context_encoder = SharedContextEncoder(
        num_layers=cfg.e_num_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
    )

  def _mean_pool_observed_hours(
      self,
      hourly_tokens: torch.Tensor,
      obs_mask: torch.Tensor,
  ) -> torch.Tensor:
    """Averages hourly tokens across hours with at least one observation."""
    batch_size = hourly_tokens.shape[0]
    tokens_fp32 = hourly_tokens.float()
    hour_observed = (
        obs_mask.view(batch_size, self.num_patches, self.patch_size)
        .float()
        .sum(dim=-1)
        > 0
    ).float()
    has_observed_hour = hour_observed.sum(dim=1, keepdim=True) > 0
    hour_weights = torch.where(
        has_observed_hour, hour_observed, torch.ones_like(hour_observed)
    ).unsqueeze(-1)
    normalized_weights = hour_weights / hour_weights.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    return (tokens_fp32 * normalized_weights).sum(dim=1)

  def _mask_blind_context_tokens(
      self,
      context_fused: torch.Tensor,
      patch_mask: torch.Tensor | None,
      mask: torch.Tensor,
      batch_size: int,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replaces blind or missing hourly context tokens with `mask_token`."""
    if patch_mask is not None:
      full_patch_mask = patch_mask
    else:
      full_patch_mask = torch.zeros(
          (batch_size, self.num_patches),
          dtype=torch.bool,
          device=context_fused.device,
      )
    hw_missing_mask = (
        mask.view(batch_size, self.num_patches, self.patch_size).sum(dim=-1)
        == 0
    )
    ultimate_blind_mask = full_patch_mask | hw_missing_mask
    expanded_mask_token = self.mask_token.expand(
        batch_size, self.num_patches, -1
    )
    masked_fused = torch.where(
        ultimate_blind_mask.unsqueeze(-1),
        expanded_mask_token.to(context_fused.dtype),
        context_fused,
    )
    return masked_fused, full_patch_mask, hw_missing_mask, ultimate_blind_mask

  def _prepare_context_tokens(
      self,
      mask: torch.Tensor,
      safe_mask: torch.Tensor,
      patch_mask: torch.Tensor | None,
      start_idx: torch.Tensor,
      context_trend: torch.Tensor,
      context_residual: torch.Tensor,
      norm_stats: torch.Tensor,
      ctx_state_stats: torch.Tensor,
      ctx_event_stats: torch.Tensor,
      ctx_roc_patches: torch.Tensor,
  ) -> _ContextTokenBundle:
    """Embeds student streams and applies mask tokens to blind patches."""
    batch_size = mask.shape[0]
    ctx_batch_sigma = norm_stats[:, 1].view(batch_size, 1, 1)
    safe_mask_patches = safe_mask.view(
        batch_size, self.num_patches, self.patch_size
    )
    context_norm_roc_patches = (
        ctx_roc_patches / ctx_batch_sigma
    ) * safe_mask_patches

    context_fused, pos_time_context, ctx_z_s, ctx_z_e = self.embedder(
        context_trend,
        context_residual,
        context_norm_roc_patches,
        ctx_state_stats,
        ctx_event_stats,
        start_idx,
        obs_mask=safe_mask_patches,
    )
    (
        context_fused,
        full_patch_mask,
        hw_missing_mask,
        ultimate_blind_mask,
    ) = self._mask_blind_context_tokens(
        context_fused, patch_mask, mask, batch_size
    )
    return _ContextTokenBundle(
        context_fused=context_fused,
        pos_time_context=pos_time_context,
        ctx_z_s=ctx_z_s,
        ctx_z_e=ctx_z_e,
        full_patch_mask=full_patch_mask,
        hw_missing_mask=hw_missing_mask,
        ultimate_blind_mask=ultimate_blind_mask,
    )

  def _decompose_student_context(
      self,
      context_x_norm: torch.Tensor,
      safe_mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Decomposes student context into trend and residual."""
    clean_trend, clean_residual = self.gaussian_filter(
        context_x_norm, safe_mask
    )
    return clean_trend * safe_mask, clean_residual * safe_mask

  def encode(
      self,
      x: torch.Tensor,
      mask: torch.Tensor,
      start_idx: torch.Tensor,
  ) -> torch.Tensor:
    """Encodes unmasked 24-hour CGM windows into window embeddings.

    Args:
      x: Raw glucose `[batch, 288, 1]` in mg/dL (zero where unobserved).
      mask: Physical observation mask `[batch, 288, 1]`.
      start_idx: 5-minute grid index of slot 0 within the day `[batch]`.

    Returns:
      Window embeddings of shape `[batch, d_model]`.
    """
    safe_mask = mask.float()
    (
        context_x_norm,
        norm_stats,
        ctx_state_stats,
        ctx_event_stats,
        ctx_roc_patches,
    ) = self.stats_block(x, safe_mask)
    context_trend, context_residual = self._decompose_student_context(
        context_x_norm, safe_mask
    )
    ctx_bundle = self._prepare_context_tokens(
        mask=safe_mask,
        safe_mask=safe_mask,
        patch_mask=None,
        start_idx=start_idx,
        context_trend=context_trend,
        context_residual=context_residual,
        norm_stats=norm_stats,
        ctx_state_stats=ctx_state_stats,
        ctx_event_stats=ctx_event_stats,
        ctx_roc_patches=ctx_roc_patches,
    )
    hourly_tokens = self.context_encoder(
        ctx_bundle.context_fused,
        ctx_bundle.pos_time_context,
        ctx_bundle.ultimate_blind_mask,
    )
    return self._mean_pool_observed_hours(hourly_tokens, safe_mask)


class PhysioCgmModel(GlucoFmEncoder):
  """GlucoFM model for self-supervised pretraining and frozen embeddings."""

  def __init__(
      self,
      config: config_lib.GlucoFmConfig | None = None,
      *,
      state_scales: torch.Tensor | None = None,
      event_scales: torch.Tensor | None = None,
  ) -> None:
    """Initializes the online encoder, EMA teacher, predictor, and TD heads.

    Args:
      config: Optional `GlucoFmConfig` instance; defaults to `GlucoFmConfig()`
        when `None`.
      state_scales: Optional `[2]` normalization scales of the State statistics
        (defaults to `_DEFAULT_STATE_SCALES`).
      event_scales: Optional `[2]` normalization scales of the Event statistics
        (defaults to `_DEFAULT_EVENT_SCALES`).
    """
    cfg = config_lib.GlucoFmConfig() if config is None else config
    super().__init__(
        cfg,
        state_scales=state_scales,
        event_scales=event_scales,
    )
    self.target_embedder = self._clone_frozen_module(self.embedder)
    self.target_gaussian_filter = self._clone_frozen_module(
        self.gaussian_filter
    )
    self.target_encoder = SharedContextEncoder(
        num_layers=cfg.e_num_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        dropout=0.0,
    )
    for param in self.target_encoder.parameters():
      param.requires_grad = False
    self.predictor = SharedPredictor(
        num_layers=cfg.p_num_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
    )
    self.kinematic_state_head = self._build_kinematic_head(cfg.d_model)
    self.kinematic_event_head = self._build_kinematic_head(cfg.d_model)
    self._init_weights()
    self.target_encoder.load_state_dict(self.context_encoder.state_dict())

  def _clone_frozen_module(self, module: nn.Module) -> nn.Module:
    """Deep-copies a submodule and freezes all of its parameters."""
    cloned = copy.deepcopy(module)
    for param in cloned.parameters():
      param.requires_grad = False
    for submod in cloned.modules():
      if isinstance(submod, nn.Dropout):
        submod.p = 0.0
    return cloned

  def _build_kinematic_head(self, d_model: int) -> nn.Sequential:
    """Builds a next-hour Temporal Dynamics (TD) MLP head."""
    return nn.Sequential(
        nn.Linear(d_model * 2, d_model, bias=False),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model // 2),
    )

  def _init_weights(self) -> None:
    _init_linear_xavier(self.kinematic_event_head)
    _init_linear_xavier(self.kinematic_state_head)

  def train(self, mode: bool = True) -> 'PhysioCgmModel':
    """Sets train/eval mode while keeping EMA target modules in eval mode."""
    super().train(mode)
    if mode:
      self.target_embedder.eval()
      self.target_encoder.eval()
      self.target_gaussian_filter.eval()
    return self

  def generate_masks(
      self,
      batch_size: int,
      device: torch.device,
      mask_ratio: float | tuple[float, float],
  ) -> torch.Tensor:
    """Samples random hourly patch masks with a per-window masking ratio.

    Args:
      batch_size: Number of windows.
      device: Device of the returned mask.
      mask_ratio: Fixed ratio, or `(min_ratio, max_ratio)` sampled uniformly per
        window.

    Returns:
      Boolean `[batch, num_patches]` mask; `True` marks masked patches. Every
      window keeps at least one visible and one masked patch.
    """
    if isinstance(mask_ratio, (tuple, list)):
      mask_ratios = torch.empty(batch_size, 1, device=device).uniform_(
          mask_ratio[0], mask_ratio[1]
      )
    else:
      mask_ratios = torch.full(
          (batch_size, 1), float(mask_ratio), device=device
      )
    num_drops = torch.clamp(
        (mask_ratios * float(self.num_patches)).long(),
        min=1,
        max=self.num_patches - 1,
    )
    num_keeps = self.num_patches - num_drops
    noise = torch.rand(batch_size, self.num_patches, device=device)
    ranks = torch.argsort(torch.argsort(noise, dim=1), dim=1)
    return ranks >= num_keeps

  def _resolve_patch_and_safe_masks(
      self,
      x: torch.Tensor,
      mask: torch.Tensor,
      mask_ratio: float | tuple[float, float] | None,
      fixed_patch_mask: torch.Tensor | None,
  ) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Resolves the hourly `patch_mask` and the visible-step `safe_mask`."""
    batch_size = x.shape[0]
    if fixed_patch_mask is not None:
      patch_mask: torch.Tensor | None = fixed_patch_mask
    elif mask_ratio is not None:
      patch_mask = self.generate_masks(batch_size, x.device, mask_ratio)
    else:
      patch_mask = None

    if patch_mask is not None:
      seq_len = self.num_patches * self.patch_size
      pixel_mask = (
          patch_mask.unsqueeze(-1)
          .repeat(1, 1, self.patch_size)
          .view(batch_size, seq_len, 1)
      )
      safe_mask = mask * (~pixel_mask).float()
    else:
      safe_mask = mask.clone()
    return patch_mask, safe_mask

  def _embed_target_tokens(
      self,
      mask: torch.Tensor,
      start_idx: torch.Tensor,
      target_trend: torch.Tensor,
      target_residual: torch.Tensor,
      target_norm_stats: torch.Tensor,
      tgt_state_stats: torch.Tensor,
      tgt_event_stats: torch.Tensor,
      tgt_roc_patches: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalizes target RoC and embeds teacher State/Event streams."""
    batch_size = start_idx.shape[0]
    target_mask_patches = mask.view(
        batch_size, self.num_patches, self.patch_size
    )
    target_batch_sigma = target_norm_stats[:, 1].view(batch_size, 1, 1)
    target_norm_roc_patches = tgt_roc_patches / target_batch_sigma
    return self.target_embedder(
        target_trend,
        target_residual,
        target_norm_roc_patches,
        tgt_state_stats,
        tgt_event_stats,
        start_idx,
        obs_mask=target_mask_patches,
    )

  def _encode_target_and_context_branches(
      self,
      x: torch.Tensor,
      mask: torch.Tensor,
      safe_mask: torch.Tensor,
      patch_mask: torch.Tensor | None,
      start_idx: torch.Tensor,
  ) -> _EncodedBranches:
    """Filters, embeds, and encodes both EMA Teacher and Student branches."""
    (
        context_x_norm,
        norm_stats,
        ctx_state_stats,
        ctx_event_stats,
        ctx_roc_patches,
    ) = self.stats_block(x, safe_mask)
    with torch.no_grad():
      (
          target_x_norm,
          target_norm_stats,
          tgt_state_stats,
          tgt_event_stats,
          tgt_roc_patches,
      ) = self.stats_block(x, mask)
      target_trend, target_residual = self.target_gaussian_filter(
          target_x_norm, mask
      )
    context_trend, context_residual = self._decompose_student_context(
        context_x_norm, safe_mask
    )
    with torch.no_grad():
      target_fused, pos_time_target, tgt_z_s, tgt_z_e = (
          self._embed_target_tokens(
              mask,
              start_idx,
              target_trend,
              target_residual,
              target_norm_stats,
              tgt_state_stats,
              tgt_event_stats,
              tgt_roc_patches,
          )
      )
    ctx_bundle = self._prepare_context_tokens(
        mask=mask,
        safe_mask=safe_mask,
        patch_mask=patch_mask,
        start_idx=start_idx,
        context_trend=context_trend,
        context_residual=context_residual,
        norm_stats=norm_stats,
        ctx_state_stats=ctx_state_stats,
        ctx_event_stats=ctx_event_stats,
        ctx_roc_patches=ctx_roc_patches,
    )
    with torch.no_grad():
      target_latents = self.target_encoder(
          target_fused, pos_time_target, ctx_bundle.hw_missing_mask
      )
    context_latents = self.context_encoder(
        ctx_bundle.context_fused,
        ctx_bundle.pos_time_context,
        ctx_bundle.ultimate_blind_mask,
    )
    return _EncodedBranches(
        context_latents=context_latents,
        target_latents=target_latents,
        act_mask=ctx_bundle.full_patch_mask,
        pos_time_context=ctx_bundle.pos_time_context,
        ctx_z_s=ctx_bundle.ctx_z_s,
        ctx_z_e=ctx_bundle.ctx_z_e,
        tgt_z_s=tgt_z_s,
        tgt_z_e=tgt_z_e,
    )

  def _predict_kinematic_heads(
      self,
      branches: _EncodedBranches,
  ) -> dict[str, torch.Tensor]:
    """Predicts next-hour State and Event tokens and detached targets."""
    student_state_t = branches.ctx_z_s[:, :-1, :]
    student_event_t = branches.ctx_z_e[:, :-1, :]
    time_t = branches.pos_time_context[:, :-1, :]
    target_k_s = branches.tgt_z_s[:, 1:, :].detach()
    target_k_e = branches.tgt_z_e[:, 1:, :].detach()
    pred_k_s = student_state_t + self.kinematic_state_head(
        torch.cat([student_state_t, student_event_t, time_t], dim=-1)
    )
    pred_k_e = student_event_t + self.kinematic_event_head(
        torch.cat([student_event_t, student_state_t, time_t], dim=-1)
    )
    return {
        'kinematic_pred_s': pred_k_s,
        'kinematic_pred_e': pred_k_e,
        'kinematic_target_s': target_k_s,
        'kinematic_target_e': target_k_e,
    }

  def forward(
      self,
      x: torch.Tensor,
      mask: torch.Tensor,
      start_idx: torch.Tensor,
      mask_ratio: float | tuple[float, float] | None = None,
      fixed_patch_mask: torch.Tensor | None = None,
  ) -> dict[str, Any]:
    """Runs Masked Contextual Representation and Temporal Dynamics passes.

    Args:
      x: Raw glucose `[batch, 288, 1]` in mg/dL (zero where unobserved).
      mask: Physical observation mask `[batch, 288, 1]`.
      start_idx: 5-minute grid index of slot 0 within the day `[batch]`.
      mask_ratio: Pretraining patch-mask ratio or `(min, max)` range; ignored
        when `fixed_patch_mask` is given.
      fixed_patch_mask: Optional precomputed boolean `[batch, 24]` patch mask.

    Returns:
      Dictionary `{'predictions': {...}, 'targets': {...}, 'patch_mask':
      [batch, 24]}` containing MCR latents (`'jepa_unified'`) and next-hour TD
      predictions and targets (`'kinematic_*'`). Use `encode` for frozen
      embedding extraction.
    """
    patch_mask, safe_mask = self._resolve_patch_and_safe_masks(
        x, mask, mask_ratio, fixed_patch_mask
    )
    branches = self._encode_target_and_context_branches(
        x, mask, safe_mask, patch_mask, start_idx
    )
    pred_latents = self.predictor(
        branches.context_latents, branches.pos_time_context
    )
    kine_dict = self._predict_kinematic_heads(branches)
    targets_dict: dict[str, torch.Tensor] = {
        'jepa_unified': branches.target_latents.detach(),
        'kinematic_target_s': kine_dict['kinematic_target_s'],
        'kinematic_target_e': kine_dict['kinematic_target_e'],
    }
    predictions_dict: dict[str, torch.Tensor] = {
        'jepa_unified': pred_latents,
        'kinematic_pred_s': kine_dict['kinematic_pred_s'],
        'kinematic_pred_e': kine_dict['kinematic_pred_e'],
    }
    return {
        'predictions': predictions_dict,
        'targets': targets_dict,
        'patch_mask': branches.act_mask,
    }
