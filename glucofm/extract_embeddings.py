# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Loads CGM input files, extracts GlucoFM window embeddings, and saves them.

This module backs the `extract_embeddings_main` command-line binary.
"""

import os
from typing import Any

from absl import logging
import numpy as np

if __package__:
  from . import data as data_lib
  from . import embeddings as embeddings_lib
else:
  import data as data_lib
  import embeddings as embeddings_lib


def _load_payload(resolved_path: str) -> dict[str, Any]:
  """Loads an `.npz` archive or an `.npy` array with `allow_pickle=False`."""
  if resolved_path.endswith('.npz'):
    with open(resolved_path, 'rb') as file_handle:
      with np.load(file_handle, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
  if resolved_path.endswith('.npy'):
    with open(resolved_path, 'rb') as file_handle:
      return {'glucose': np.asarray(np.load(file_handle, allow_pickle=False))}
  raise ValueError(
      f'Unsupported input file format {resolved_path!r}; expected .parquet, '
      '.npz, or .npy.'
  )


def load_inputs(
    input_path: str | os.PathLike[str],
    start_minute: int | None = None,
) -> dict[str, np.ndarray]:
  """Loads and validates single-day 5m CGM windows from disk.

  Args:
    input_path: Path to a single-day `.parquet` table (`Timestamp_List`,
      `Glucose_List`), an `.npz` archive containing `'glucose'`, or an `.npy`
      array of shape `[N, 288]`.
    start_minute: Optional minute of day in `[0, 1439]` for slot 0 when loading
      an `.npy` array or an `.npz` archive that omits both `'start_index'` and
      `'start_minute'`. Must be `None` for `.parquet` inputs.

  Returns:
    Validated dictionary with `'glucose'` (`float32 [N, 288]`), `'observed'`
    (`bool [N, 288]`), `'start_index'` (`int64 [N]`), and `'start_minute'`
    (`int64 [N]`).

  Raises:
    ValueError: If `input_path` has an unsupported extension, if a non-Parquet
      archive is missing `'glucose'`, if an array input lacks both embedded
      start offsets and `start_minute`, or if `start_minute` is invalid or
      supplied alongside a `.parquet` input or an archive that already embeds
      `'start_index'` or `'start_minute'`.
  """
  resolved_path = os.fspath(input_path)
  if resolved_path.endswith('.parquet'):
    if start_minute is not None:
      raise ValueError(
          'start_minute override is not supported for .parquet inputs, which '
          'derive per-window start_index values from Timestamp_List.'
      )
    frame = data_lib.read_cgm_frame(resolved_path, field='input_path')
    return data_lib.align_dataframe_windows(frame)

  payload = _load_payload(resolved_path)
  if 'glucose' not in payload:
    raise ValueError(
        f'Input file {resolved_path!r} must contain a `glucose` array; '
        f'found keys {sorted(payload.keys())}.'
    )
  resolved_start_index = payload.get('start_index')
  resolved_start_minute = payload.get('start_minute')
  if resolved_start_index is None and resolved_start_minute is None:
    if start_minute is None:
      raise ValueError(
          f'Input file {resolved_path!r} does not contain `start_index` or '
          '`start_minute`; include one in the archive or pass explicit '
          '`start_minute` / `--start_minute` in [0, 1439].'
      )
    resolved_start_minute = start_minute
  elif start_minute is not None:
    raise ValueError(
        'start_minute override is not supported when the input archive already '
        'contains `start_index` or `start_minute`.'
    )
  return data_lib.validate_cgm_windows(
      glucose=np.asarray(payload['glucose']),
      start_index=resolved_start_index,
      start_minute=resolved_start_minute,
      observed=payload.get('observed'),
  )


def _validate_npy_output_path(output_path: str | os.PathLike[str]) -> str:
  """Validates and returns `output_path` as an `.npy` destination string."""
  resolved_output_path = os.fspath(output_path)
  if not resolved_output_path.endswith('.npy'):
    raise ValueError(
        f'Unsupported output file format {resolved_output_path!r}; expected '
        '.npy.'
    )
  return resolved_output_path


def save_embeddings(
    window_embeddings: np.ndarray,
    output_path: str | os.PathLike[str],
) -> None:
  """Writes window embeddings to an `.npy` file.

  Args:
    window_embeddings: `float32` numpy array of window embeddings (`[N, 128]`).
    output_path: Destination `.npy` file path.

  Raises:
    ValueError: If `output_path` does not end with `.npy`.
  """
  resolved_output_path = _validate_npy_output_path(output_path)
  parent_dir = os.path.dirname(resolved_output_path)
  if parent_dir:
    os.makedirs(parent_dir, exist_ok=True)
  with open(resolved_output_path, 'wb') as file_handle:
    np.save(file_handle, window_embeddings)


def run_embedding_extraction(
    checkpoint_path: str | os.PathLike[str],
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    batch_size: int = embeddings_lib.DEFAULT_BATCH_SIZE,
    device: str = 'cpu',
    start_minute: int | None = None,
) -> np.ndarray:
  """Loads weights and input windows, extracts window embeddings, and saves `.npy`.

  Args:
    checkpoint_path: Path to a GlucoFM weights directory (containing
      `model.safetensors` and optional `config.json`) or a `.safetensors` file.
    input_path: Path to an input `.parquet`, `.npz`, or `.npy` file.
    output_path: Destination `.npy` file path.
    batch_size: Inference mini-batch size.
    device: PyTorch device string (e.g., `'cpu'` or `'cuda'`).
    start_minute: Optional minute of day in `[0, 1439]` of slot 0 for `.npy`
      arrays or `.npz` archives that omit `'start_index'` and `'start_minute'`.
      Must be `None` for `.parquet` inputs.

  Returns:
    `float32` numpy array of window embeddings with shape `[N, 128]`.

  Raises:
    ValueError: If `output_path` does not end with `.npy`, a checkpoint config
      is invalid, or inputs violate the CGM contract.
  """
  resolved_output_path = _validate_npy_output_path(output_path)
  model = embeddings_lib.load_pretrained_model(
      checkpoint=checkpoint_path, device=device
  )
  inputs = load_inputs(input_path=input_path, start_minute=start_minute)
  window_embeddings = embeddings_lib.extract_embeddings_from_validated(
      model=model,
      validated=inputs,
      batch_size=batch_size,
  )
  save_embeddings(window_embeddings, resolved_output_path)
  logging.info('Saved window embeddings to %s', resolved_output_path)
  return window_embeddings
