# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Configuration dataclasses and constants for GlucoFM.

This module centralizes the 24-hour grid geometry, the default checkpoint
environment variable, and the `GlucoFmConfig` hyperparameters of the GlucoFM
model.
"""

import dataclasses
import math
import os

MIN_PHYSIOLOGICAL_GLUCOSE_MGDL: float = 18.0
MAX_PHYSIOLOGICAL_GLUCOSE_MGDL: float = 600.0
LOW_GLUCOSE_READING_MGDL: float = 39.0
HIGH_GLUCOSE_READING_MGDL: float = 401.0

# Fixed 24-hour 5-minute CGM grid geometry.
SECONDS_PER_MINUTE: int = 60
MINUTES_PER_DAY: int = 1440
SAMPLE_MINUTES: int = 5
POINTS_PER_WINDOW: int = 288
PATCH_SIZE: int = 12

# Default pretrained GlucoFM checkpoint environment variable.
DEFAULT_WEIGHTS_ENV_VAR: str = 'GLUCOFM_WEIGHTS_PATH'


def get_default_weights_path() -> str:
  """Returns the stripped `$GLUCOFM_WEIGHTS_PATH` value, or `''` when unset."""
  return os.environ.get(DEFAULT_WEIGHTS_ENV_VAR, '').strip()


@dataclasses.dataclass(frozen=True)
class GlucoFmConfig:
  """Configuration for GlucoFM architecture and self-supervised pretraining.

  Attributes:
    d_model: Shared Transformer representation dimension (128).
    n_heads: Number of multi-head self-attention heads (4).
    d_ff: Feed-forward hidden dimension in Transformer layers (256).
    e_num_layers: Number of layers in the online/target context encoders (3).
    p_num_layers: Number of layers in the latent predictor (1).
    patch_size: Number of 5-minute points per hourly patch (12).
    seq_len: Number of 5-minute grid points per single-day window (288).
    dropout: Dropout rate across tokenizer, encoder, and predictor layers (0.0).
    event_kernel_size: Convolution kernel size of the Event stream's waveform
      and RoC `Conv1dExtractor` blocks (`3`).
    state_kernel_size: Convolution kernel size of the State stream's trend and
      intra-patch diff `Conv1dExtractor` blocks (`3`).
    init_sigma: Initial causal Gaussian bandwidth `sigma` in 5-minute steps
      (`6.0`, must lie in `[2.0, max_sigma]`).
    max_sigma: Upper bound on the learnable causal Gaussian bandwidth `sigma` in
      5-minute steps (`12.0`, in `(2.0, 12.0]`, determining `kernel_size =
      ceil(3 * max_sigma) + 1`; `12.0` gives `37` taps).
    time_gate_init: Initial value of every channel of `embedder.time_gate`
      (`0.0`).
    time_proj_init_std: Truncated-normal std of
      `CircularTimeEmbedding.projector` weights (`0.02`, must be positive).
    seed: Base random seed for reproducible initialization and training (42).
    epochs: Number of self-supervised pretraining epochs (120).
    batch_size: Mini-batch size for pretraining and validation (128).
    learning_rate: Peak AdamW learning rate of the standard parameter groups
      (`1e-4`).
    sigma_learning_rate: Learning rate of the learnable Gaussian bandwidth
      `gaussian_filter.raw_sigma` (`1e-4`).
    sigma_weight_decay: AdamW weight decay of `gaussian_filter.raw_sigma`
      (`1e-2`).
    weight_decay: AdamW weight decay for matrix parameters (1e-2).
    warmup_ratio: Fraction of total training steps used for linear warmup (0.2).
    ema_base_tau: Initial EMA momentum for the target teacher network (0.997).
    ema_final_tau: Final EMA momentum reached by cosine annealing (1.0).
    adamw_betas: AdamW exponential decay rates `(beta1, beta2)`.
    mask_ratio: `(min_ratio, max_ratio)` range of masked hourly patches.
    lambda_jepa: Loss weight for Masked Contextual Representation (MCR) (1.0).
    lambda_kinematic: Loss weight for Temporal Dynamics (TD) prediction (1.0).
    mcr_target_rms: Target RMS scale for detached batch-within-slot MCR target
      normalization (`0.24`).
    mcr_rms_floor: Lower bound on estimated slot RMS before division (`0.02`).
    aug_wander_prob: Base probability of applying sinusoidal baseline drift
      augmentation per training window (`0.25`).
    aug_compression_prob: Base probability of applying a transient V-shaped
      compression drop per training window (`0.10`).
    aug_decimation_prob: Base probability of subsampling a dense 5-minute window
      down to a 15-minute cadence (`0.40`).
    aug_disconnection_prob: Base probability of dropping one to three short
      contiguous spans per training window (`0.05`).
    aug_overlap_penalty: Multiplicative probability decay factor applied after
      each triggered augmentation in a window (`0.25`).
  """

  d_model: int = 128
  n_heads: int = 4
  d_ff: int = 256
  e_num_layers: int = 3
  p_num_layers: int = 1
  patch_size: int = 12
  seq_len: int = 288
  dropout: float = 0.0
  event_kernel_size: int = 3
  state_kernel_size: int = 3
  init_sigma: float = 6.0
  max_sigma: float = 12.0
  time_gate_init: float = 0.0
  time_proj_init_std: float = 0.02
  seed: int = 42
  epochs: int = 120
  batch_size: int = 128
  learning_rate: float = 1e-4
  sigma_learning_rate: float = 1e-4
  sigma_weight_decay: float = 1e-2
  weight_decay: float = 1e-2
  warmup_ratio: float = 0.2
  ema_base_tau: float = 0.997
  ema_final_tau: float = 1.0
  adamw_betas: tuple[float, float] = (0.9, 0.95)
  mask_ratio: tuple[float, float] = (0.5, 0.6)
  lambda_jepa: float = 1.0
  lambda_kinematic: float = 1.0
  mcr_target_rms: float = 0.24
  mcr_rms_floor: float = 0.02
  aug_wander_prob: float = 0.25
  aug_compression_prob: float = 0.10
  aug_decimation_prob: float = 0.40
  aug_disconnection_prob: float = 0.05
  aug_overlap_penalty: float = 0.25

  def __post_init__(self) -> None:
    if self.seq_len != POINTS_PER_WINDOW or self.patch_size != PATCH_SIZE:
      raise ValueError(
          'GlucoFM requires seq_len=288 (24h at 5min) and patch_size=12 '
          f'(1h patches); got seq_len={self.seq_len}, '
          f'patch_size={self.patch_size}.'
      )
    if self.d_model % 2 != 0:
      raise ValueError(
          f'd_model must be even for the two-stream split; got {self.d_model}.'
      )
    if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
      raise ValueError(
          f'd_model ({self.d_model}) must be divisible by n_heads'
          f' ({self.n_heads}).'
      )
    if (self.d_model // self.n_heads) % 2 != 0:
      raise ValueError(
          'head_dim (d_model // n_heads) must be even; got'
          f' d_model={self.d_model}, n_heads={self.n_heads}.'
      )
    if not 0.0 < self.mask_ratio[0] <= self.mask_ratio[1] < 1.0:
      raise ValueError(
          f'mask_ratio must satisfy 0 < min <= max < 1; got {self.mask_ratio}.'
      )
    if self.event_kernel_size <= 0 or self.event_kernel_size % 2 == 0:
      raise ValueError(
          'event_kernel_size must be a positive odd integer; got'
          f' {self.event_kernel_size}.'
      )
    if self.state_kernel_size <= 0 or self.state_kernel_size % 2 == 0:
      raise ValueError(
          'state_kernel_size must be a positive odd integer; got'
          f' {self.state_kernel_size}.'
      )
    if (
        not math.isfinite(self.mcr_target_rms)
        or not math.isfinite(self.mcr_rms_floor)
        or self.mcr_target_rms <= 0.0
        or self.mcr_rms_floor <= 0.0
    ):
      raise ValueError(
          'mcr_target_rms and mcr_rms_floor must be positive; got'
          f' mcr_target_rms={self.mcr_target_rms},'
          f' mcr_rms_floor={self.mcr_rms_floor}.'
      )
    if (
        isinstance(self.max_sigma, bool)
        or not math.isfinite(self.max_sigma)
        or not 2.0 < self.max_sigma <= 12.0
    ):
      raise ValueError(
          f'max_sigma must be in (2.0, 12.0]; got {self.max_sigma}.'
      )
    if (
        isinstance(self.init_sigma, bool)
        or not math.isfinite(self.init_sigma)
        or not 2.0 <= self.init_sigma <= self.max_sigma
    ):
      raise ValueError(
          'init_sigma must be in [2.0, max_sigma]; got'
          f' init_sigma={self.init_sigma}, max_sigma={self.max_sigma}.'
      )
    if (
        not math.isfinite(self.sigma_learning_rate)
        or self.sigma_learning_rate < 0.0
    ):
      raise ValueError(
          'sigma_learning_rate must be non-negative; got'
          f' {self.sigma_learning_rate}.'
      )
    if (
        not math.isfinite(self.sigma_weight_decay)
        or self.sigma_weight_decay < 0.0
    ):
      raise ValueError(
          'sigma_weight_decay must be non-negative; got'
          f' {self.sigma_weight_decay}.'
      )
    if self.e_num_layers <= 0 or self.p_num_layers <= 0:
      raise ValueError(
          'e_num_layers and p_num_layers must be positive; got'
          f' e_num_layers={self.e_num_layers},'
          f' p_num_layers={self.p_num_layers}.'
      )
    if (
        not math.isfinite(self.time_proj_init_std)
        or self.time_proj_init_std <= 0.0
    ):
      raise ValueError(
          f'time_proj_init_std must be positive; got {self.time_proj_init_std}.'
      )
    for prob_field, prob_val in (
        ('aug_wander_prob', self.aug_wander_prob),
        ('aug_compression_prob', self.aug_compression_prob),
        ('aug_decimation_prob', self.aug_decimation_prob),
        ('aug_disconnection_prob', self.aug_disconnection_prob),
        ('aug_overlap_penalty', self.aug_overlap_penalty),
    ):
      if not 0.0 <= prob_val <= 1.0:
        raise ValueError(f'{prob_field} must be in [0.0, 1.0]; got {prob_val}.')
