# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Interfaces for loading GlucoFM weights and extracting window embeddings.

GlucoFM extracts 128-dimensional window embeddings (`[N, 128]`), defined as the
mean of the hourly `context_encoder` tokens across hours that contain at least
one observed reading (each validated window requires at least one observed
reading).

Input Contract for Window Embedding Extraction:
  - Timestamped segments (`GlucoFmEmbedder.embed_segments`): one
    `(timestamps, glucose)` pair or a sequence of `(timestamps_i, glucose_i)`
    pairs with 1:1 naive local timestamps spanning less than 24 hours.
  - Pre-aligned `[N, 288]` windows (`GlucoFmEmbedder.embed_windows`,
    `extract_embeddings_from_validated`):
      - `glucose`: 2D float array of shape `[N, 288]` (or 1D `[288]` / 3D
        `[N, 288, 1]`) containing raw glucose in mg/dL sampled every 5 minutes
        over a single-day 24-hour grid.
      - `start_index` (integer in `[0, 287]`) or `start_minute` (integer in
        `[0, 1439]`, where `start_index = start_minute // 5`): required
        time-of-day offset of slot 0.
      - `observed`: Optional 2D boolean mask of shape `[N, 288]` indicating
        valid hardware observations. Defaults to `np.isfinite(glucose)`.
"""

import collections
from collections.abc import Mapping
import dataclasses
import json
import os
from typing import Any

import numpy as np
from safetensors import torch as safetensors_torch
import torch

if __package__:
  from . import config as config_lib
  from . import data as data_lib
  from . import model as model_lib
else:
  import config as config_lib
  import data as data_lib
  import model as model_lib

DEFAULT_BATCH_SIZE: int = 128
SAFETENSORS_WEIGHTS_FILENAME: str = 'model.safetensors'
CONFIG_FILENAME: str = 'config.json'
_ENCODER_CONFIG_FIELDS: tuple[str, ...] = (
    'seq_len',
    'patch_size',
    'd_model',
    'n_heads',
    'd_ff',
    'e_num_layers',
    'dropout',
    'init_sigma',
    'max_sigma',
    'event_kernel_size',
    'state_kernel_size',
    'time_gate_init',
    'time_proj_init_std',
)
_UNSUPPORTED_WEIGHTS_SUFFIXES: tuple[str, ...] = (
    '.pth',
    '.pt',
    '.ckpt',
    '.bin',
)


def _matches_allowlist_entry(key: str, entry: str) -> bool:
  """Returns whether `key` matches exact `entry` or prefix `entry` (`*.`)."""
  return key.startswith(entry) if entry.endswith('.') else key == entry


def _is_encoder_state_key(key: str) -> bool:
  """Returns whether `key` matches `model.ENCODER_STATE_ALLOWLIST`."""
  return any(
      _matches_allowlist_entry(key, entry)
      for entry in model_lib.ENCODER_STATE_ALLOWLIST
  )


def extract_encoder_state_dict(
    state_dict: Mapping[str, Any],
) -> collections.OrderedDict[str, Any]:
  """Returns the online `GlucoFmEncoder` entries from a GlucoFM `state_dict`.

  Args:
    state_dict: Either an online `GlucoFmEncoder` `state_dict` or a full
      pretraining `PhysioCgmModel` `state_dict`.

  Returns:
    `collections.OrderedDict` containing only the allowlisted online
    `GlucoFmEncoder` parameters and buffers (`mask_token`,
    `gaussian_filter.*`, `embedder.*`, and `context_encoder.*`).

  Raises:
    ValueError: If `state_dict` contains unexpected keys outside
      `PhysioCgmModel` or omits any allowlisted encoder component.
  """
  unexpected_keys = sorted(
      key
      for key in state_dict.keys()
      if not _is_encoder_state_key(key)
      and not key.startswith(model_lib.PRETRAINING_ONLY_PREFIXES)
  )
  if unexpected_keys:
    raise ValueError(f'state_dict contains unexpected keys: {unexpected_keys}.')
  selected: collections.OrderedDict[str, Any] = collections.OrderedDict(
      (key, value)
      for key, value in state_dict.items()
      if _is_encoder_state_key(key)
  )
  missing_entries = [
      entry
      for entry in model_lib.ENCODER_STATE_ALLOWLIST
      if not any(_matches_allowlist_entry(key, entry) for key in selected)
  ]
  if missing_entries:
    raise ValueError(
        'state_dict is missing required GlucoFmEncoder entries: '
        f'{missing_entries}.'
    )
  return selected


def _encoder_config_dict(cfg: config_lib.GlucoFmConfig) -> dict[str, Any]:
  """Returns the JSON-serializable encoder architecture config fields."""
  full_cfg = dataclasses.asdict(cfg)
  return {field: full_cfg[field] for field in _ENCODER_CONFIG_FIELDS}


def save_weights(
    state_dict: Mapping[str, Any],
    weights_path: str | os.PathLike[str],
    config: config_lib.GlucoFmConfig,
) -> None:
  """Saves online `GlucoFmEncoder` weights in Hugging Face `safetensors` format.

  When `state_dict` comes from a full pretraining `PhysioCgmModel`, pretraining-
  only branches (EMA teacher, latent predictor, and kinematic projection heads)
  are stripped via `extract_encoder_state_dict` before writing so that saved
  inference checkpoints contain only the online encoder weights.

  Args:
    state_dict: PyTorch state dictionary from `GlucoFmEncoder` or
      `PhysioCgmModel`.
    weights_path: Destination model directory (where `model.safetensors` and
      `config.json` are written) or explicit `.safetensors` file path (writing
      a sibling `config.json` in the same directory).
    config: `GlucoFmConfig` whose encoder architecture fields are serialized to
      `config.json`.

  Raises:
    ValueError: If `weights_path` is empty or has an unsupported file extension.
  """
  encoder_state_dict = extract_encoder_state_dict(state_dict)
  weights_path_str = os.fspath(weights_path).strip()
  if not weights_path_str:
    raise ValueError('weights_path must not be empty.')
  if weights_path_str.lower().endswith('.safetensors'):
    safetensors_path = weights_path_str
    target_dir = os.path.dirname(weights_path_str)
    if target_dir:
      os.makedirs(target_dir, exist_ok=True)
  else:
    ext = os.path.splitext(weights_path_str)[1].lower()
    if ext in _UNSUPPORTED_WEIGHTS_SUFFIXES:
      raise ValueError(
          f'Unsupported weights path {weights_path_str!r}; provide a model '
          'directory or a .safetensors file path.'
      )
    target_dir = weights_path_str
    os.makedirs(target_dir, exist_ok=True)
    safetensors_path = os.path.join(target_dir, SAFETENSORS_WEIGHTS_FILENAME)

  config_path = (
      os.path.join(target_dir, CONFIG_FILENAME)
      if target_dir
      else CONFIG_FILENAME
  )
  tensors_to_save: dict[str, torch.Tensor] = {
      key: (
          value.detach().cpu().contiguous()
          if isinstance(value, torch.Tensor)
          else value
      )
      for key, value in encoder_state_dict.items()
  }
  tmp_weights_path = f'{safetensors_path}.tmp.{os.getpid()}'
  safetensors_torch.save_file(
      tensors_to_save, tmp_weights_path, metadata={'format': 'pt'}
  )
  os.replace(tmp_weights_path, safetensors_path)

  tmp_config_path = f'{config_path}.tmp.{os.getpid()}'
  with open(tmp_config_path, 'w', encoding='utf-8') as cfg_handle:
    json.dump(_encoder_config_dict(config), cfg_handle, indent=2)
    cfg_handle.write('\n')
  os.replace(tmp_config_path, config_path)


def _parse_config_mapping(
    raw_cfg: Mapping[str, Any],
) -> config_lib.GlucoFmConfig:
  """Validates and converts a serialized config mapping into `GlucoFmConfig`."""
  fields = dataclasses.fields(config_lib.GlucoFmConfig)
  valid_fields = {field.name for field in fields}
  unknown_keys = sorted(set(raw_cfg) - valid_fields)
  if unknown_keys:
    raise ValueError(
        f'Checkpoint config contains unknown GlucoFmConfig keys {unknown_keys}.'
    )
  tuple_fields = {
      field.name for field in fields if isinstance(field.default, tuple)
  }
  coerced_cfg: dict[str, Any] = {
      key: (
          tuple(value)
          if key in tuple_fields and isinstance(value, list)
          else value
      )
      for key, value in raw_cfg.items()
  }
  return config_lib.GlucoFmConfig(**coerced_cfg)


def _resolve_safetensors_path(weights_path_str: str) -> str:
  """Resolves a model directory or `.safetensors` path to a weights file."""
  if not os.path.exists(weights_path_str):
    raise FileNotFoundError(
        f'Weights path does not exist: {weights_path_str!r}.'
    )
  if os.path.isdir(weights_path_str):
    candidate = os.path.join(weights_path_str, SAFETENSORS_WEIGHTS_FILENAME)
    if not os.path.isfile(candidate):
      raise FileNotFoundError(
          f'Directory {weights_path_str!r} does not contain '
          f'{SAFETENSORS_WEIGHTS_FILENAME!r}.'
      )
    return candidate
  if not weights_path_str.lower().endswith('.safetensors'):
    raise ValueError(
        f'Unsupported weights file {weights_path_str!r}; expected a '
        '.safetensors file or a directory containing '
        f'{SAFETENSORS_WEIGHTS_FILENAME}.'
    )
  return weights_path_str


def _load_sibling_config_json(
    weights_path_str: str,
) -> Mapping[str, Any] | None:
  """Loads an optional sibling `config.json` mapping for `.safetensors`."""
  config_path = os.path.join(
      os.path.dirname(weights_path_str), CONFIG_FILENAME
  )
  if not os.path.exists(config_path):
    return None
  with open(config_path, 'r', encoding='utf-8') as cfg_handle:
    try:
      parsed_cfg = json.load(cfg_handle)
    except json.JSONDecodeError as exc:
      raise ValueError(
          f'Invalid JSON in checkpoint config file {config_path!r}: {exc}'
      ) from exc
  if not isinstance(parsed_cfg, Mapping):
    raise ValueError(
        f'Checkpoint config file {config_path!r} must contain a JSON '
        f'object; got {type(parsed_cfg).__name__}.'
    )
  return parsed_cfg


def load_pretrained_model(
    checkpoint: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    config: config_lib.GlucoFmConfig | None = None,
    device: str | torch.device = 'cpu',
) -> model_lib.GlucoFmEncoder:
  """Restores a frozen `GlucoFmEncoder` from Hugging Face `safetensors` weights.

  Args:
    checkpoint: Path to a Hugging Face model directory (containing
      `model.safetensors` and an optional `config.json`), a `.safetensors`
      weights file, or an in-memory checkpoint mapping (`{'state_dict',
      'config'}` or a plain `state_dict`). When `None` or blank, resolves via
      `config.get_default_weights_path()`.
    config: Optional `GlucoFmConfig` override. When `None`, reads a sibling
      `config.json` alongside `.safetensors` (or `'config'` in an in-memory
      mapping) if present, and falls back to `config.GlucoFmConfig()`.
    device: Target PyTorch device string or `torch.device` (for example, `'cpu'`
      or `'cuda'`).

  Returns:
    Frozen `GlucoFmEncoder` instance in evaluation mode (`eval()`).

  Raises:
    FileNotFoundError: If `checkpoint` resolves to a path that does not exist,
      or a directory that does not contain `model.safetensors`.
    ValueError: If no checkpoint is provided, a file path does not end with
      `.safetensors`, `checkpoint` is not a valid mapping, a sibling
      `config.json` file contains invalid JSON or a non-mapping top-level value,
      or a serialized config contains unknown or invalid `GlucoFmConfig`
      entries.
    RuntimeError: If `state_dict` contains pretraining-only `PhysioCgmModel`
      keys or if `state_dict` keys or tensor shapes do not match `config`.
  """
  weights_path_str: str | None = None
  if checkpoint is None or (
      isinstance(checkpoint, (str, os.PathLike))
      and not os.fspath(checkpoint).strip()
  ):
    resolved_default = config_lib.get_default_weights_path()
    if not resolved_default:
      raise ValueError(
          'Provide a `checkpoint` path or set the '
          f'{config_lib.DEFAULT_WEIGHTS_ENV_VAR} environment variable.'
      )
    weights_path_str = resolved_default
  elif isinstance(checkpoint, (str, os.PathLike)):
    weights_path_str = os.fspath(checkpoint).strip()

  state_dict: Mapping[str, Any]
  embedded_cfg: Mapping[str, Any] | None = None
  if weights_path_str is not None:
    resolved_safetensors_path = _resolve_safetensors_path(weights_path_str)
    with open(resolved_safetensors_path, 'rb') as file_handle:
      loaded = safetensors_torch.load(file_handle.read())
    if not isinstance(loaded, Mapping):
      raise ValueError(
          'Expected a state_dict mapping from safetensors; got '
          f'{type(loaded).__name__}.'
      )
    state_dict = loaded
    if config is None:
      embedded_cfg = _load_sibling_config_json(resolved_safetensors_path)
  else:
    if not isinstance(checkpoint, Mapping):
      raise ValueError(
          'Expected a checkpoint path or state_dict mapping; got '
          f'{type(checkpoint).__name__}.'
      )
    if 'state_dict' in checkpoint:
      raw_state_dict = checkpoint['state_dict']
      if not isinstance(raw_state_dict, Mapping):
        raise ValueError('Checkpoint `state_dict` entry must be a mapping.')
      state_dict = raw_state_dict
      raw_embedded_cfg = checkpoint.get('config')
      if raw_embedded_cfg is not None and not isinstance(
          raw_embedded_cfg, Mapping
      ):
        raise ValueError('Checkpoint `config` entry must be a mapping.')
      embedded_cfg = raw_embedded_cfg
    else:
      state_dict = checkpoint

  if config is not None:
    resolved_config = config
  elif embedded_cfg is not None:
    resolved_config = _parse_config_mapping(embedded_cfg)
  else:
    resolved_config = config_lib.GlucoFmConfig()

  pretraining_only_keys = sorted(
      key
      for key in state_dict.keys()
      if isinstance(key, str)
      and key.startswith(model_lib.PRETRAINING_ONLY_PREFIXES)
  )
  if pretraining_only_keys:
    raise RuntimeError(
        'Checkpoint contains pretraining-only PhysioCgmModel keys '
        f'(found {len(pretraining_only_keys)} keys such as '
        f'{pretraining_only_keys[:3]}). Prune the state_dict with '
        'embeddings.extract_encoder_state_dict or save it with '
        'embeddings.save_weights before loading into GlucoFmEncoder.'
    )

  model = model_lib.GlucoFmEncoder(resolved_config)
  model.load_state_dict(state_dict, strict=True)
  model.to(torch.device(device)).eval()
  model.requires_grad_(False)
  return model


@torch.no_grad()
def extract_embeddings_from_validated(
    model: model_lib.GlucoFmEncoder,
    validated: Mapping[str, np.ndarray],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
  """Extracts `[N, d_model]` window embeddings from validated `[N, 288]` inputs.

  Args:
    model: Frozen `GlucoFmEncoder` instance (or `PhysioCgmModel` subclass).
    validated: Validated window mapping from `data.validate_cgm_windows`,
      `data.align_cgm_segments`, or `data.align_dataframe_windows`.
    batch_size: Mini-batch size for model inference.

  Returns:
    `float32` numpy array of window embeddings with shape `[N, d_model]`.

  Raises:
    ValueError: If `batch_size` is less than 1.
  """
  if batch_size < 1:
    raise ValueError('batch_size must be positive.')
  device = next(model.parameters()).device
  model.eval()
  batches: list[np.ndarray] = []
  num_samples = len(validated['glucose'])

  for start in range(0, num_samples, batch_size):
    end = start + batch_size
    window_batch = model.encode(
        torch.as_tensor(
            validated['glucose'][start:end, :, np.newaxis],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            validated['observed'][start:end, :, np.newaxis],
            dtype=torch.float32,
            device=device,
        ),
        torch.as_tensor(
            validated['start_index'][start:end],
            dtype=torch.long,
            device=device,
        ),
    )
    batches.append(window_batch.detach().cpu().numpy().astype(np.float32))

  return np.concatenate(batches, axis=0)


class GlucoFmEmbedder:
  """High-level interface for extracting frozen GlucoFM window embeddings.

  Attributes:
    model: Frozen `GlucoFmEncoder` encoder in evaluation mode.
    batch_size: Mini-batch size used during window embedding extraction.
  """

  def __init__(
      self,
      model: model_lib.GlucoFmEncoder,
      batch_size: int = DEFAULT_BATCH_SIZE,
  ) -> None:
    """Initializes the instance.

    Args:
      model: Trained `GlucoFmEncoder` instance (or `PhysioCgmModel` subclass).
      batch_size: Mini-batch size used during window embedding extraction.

    Raises:
      ValueError: If `batch_size` is less than 1.
    """
    if batch_size < 1:
      raise ValueError('batch_size must be positive.')
    self.model = model
    self.model.eval()
    self.model.requires_grad_(False)
    self.batch_size = int(batch_size)

  @classmethod
  def from_checkpoint(
      cls,
      checkpoint: Mapping[str, Any] | str | os.PathLike[str] | None = None,
      config: config_lib.GlucoFmConfig | None = None,
      device: str | torch.device = 'cpu',
      batch_size: int = DEFAULT_BATCH_SIZE,
  ) -> 'GlucoFmEmbedder':
    """Constructs a `GlucoFmEmbedder` from Hugging Face `safetensors` weights.

    Args:
      checkpoint: Path to a Hugging Face model directory (containing
        `model.safetensors` and optional `config.json`), a `.safetensors`
        weights file, or an in-memory checkpoint mapping (`{'state_dict',
        'config'}` or plain `state_dict`). When `None`, resolves via
        `config.get_default_weights_path()`.
      config: Optional `GlucoFmConfig` override; when `None`, reads a sibling
        `config.json` file alongside `.safetensors` (or `'config'` in an
        in-memory mapping) if present, or falls back to
        `config.GlucoFmConfig()`.
      device: Target PyTorch device string or `torch.device`.
      batch_size: Mini-batch size for model inference.

    Returns:
      Initialized `GlucoFmEmbedder` with a frozen model in `eval()` mode.
    """
    restored = load_pretrained_model(
        checkpoint=checkpoint, config=config, device=device
    )
    return cls(model=restored, batch_size=batch_size)

  def embed_windows(
      self,
      glucose: data_lib.ArrayLike,
      start_index: data_lib.StartValueLike = None,
      start_minute: data_lib.StartValueLike = None,
      observed: data_lib.ArrayLike | None = None,
  ) -> np.ndarray:
    """Extracts `[N, 128]` window embeddings for pre-gridded `[N, 288]` windows.

    Args:
      glucose: Array or tensor of shape `[N, 288]` (or 1D `[288]` / 3D `[N, 288,
        1]`) containing raw 5-minute glucose values in mg/dL.
      start_index: Optional 5-minute grid start index (`0..287`). When `None`,
        `start_minute` is required and `start_index` is floored via
        `start_minute // 5`.
      start_minute: Optional minute of day (`0..1439`). Required when
        `start_index` is `None`.
      observed: Optional boolean mask of shape `[N, 288]`. When `None`, inferred
        as `np.isfinite(glucose)`.

    Returns:
      `float32` numpy array of window embeddings with shape `[N, 128]`.
    """
    validated = data_lib.validate_cgm_windows(
        glucose=glucose,
        start_index=start_index,
        start_minute=start_minute,
        observed=observed,
    )
    return extract_embeddings_from_validated(
        model=self.model,
        validated=validated,
        batch_size=self.batch_size,
    )

  def embed_segments(
      self,
      segments: data_lib.SegmentsInput,
  ) -> np.ndarray:
    """Aligns `< 24h` `(timestamps, glucose)` segment(s) and extracts window embeddings.

    Args:
      segments: Either one `(timestamps, glucose)` pair or a non-empty sequence
        of `(timestamps_i, glucose_i)` pairs, where every glucose measurement is
        paired 1:1 with a timezone-naive local wall-clock timestamp and each
        segment spans less than 24 hours.

    Returns:
      `float32` numpy array of window embeddings with shape `[N, 128]`.
    """
    aligned = data_lib.align_cgm_segments(segments)
    return extract_embeddings_from_validated(
        model=self.model,
        validated=aligned,
        batch_size=self.batch_size,
    )
