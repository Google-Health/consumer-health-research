# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Input data contracts, grid alignment, datasets, and I/O for GlucoFM.

Every GlucoFM encoder input represents a single-day 24-hour CGM window with
288 positions spaced 5 minutes apart:
  - `glucose`: float32 array of shape `[N, 288]` (or 1D `[288]` / 3D
    `[N, 288, 1]`) containing raw glucose in mg/dL.
  - `observed`: bool array of shape `[N, 288]` indicating hardware-observed
    measurements. Missing positions are zero-filled and excluded from
    normalization and pooling without linear interpolation.
  - `start_index`: int64 array of shape `[N]` in `[0, 287]` giving the 5-minute
    grid index of the first position within the day (alternatively specified via
    `start_minute` in `[0, 1439]`). Pre-gridded array callers must provide
    `start_index` or `start_minute` explicitly.

Timestamped single-day segments (`align_cgm_segments`, `align_single_segment`)
require 1:1 naive local `(timestamps, glucose)` pairs spanning less than 24
hours and align readings onto the 5-minute grid via a shared `round` + `ceil`
greedy scan (`assign_greedy_grid_slots`).
"""

from collections.abc import Mapping, Sequence
import datetime
import math
import os
import re
from typing import Any, TypeAlias

from absl import logging
import numpy as np
import pandas as pd
import torch
from torch.utils import data as torch_data

if __package__:
  from . import config as config_lib
else:
  import config as config_lib

# A NumPy array, PyTorch tensor, or (nested) Python sequence of numbers.
ArrayLike: TypeAlias = np.ndarray | torch.Tensor | Sequence[Any]
# Per-window start indices/minutes, a scalar broadcast to all windows, or None.
StartValueLike: TypeAlias = ArrayLike | int | float | None
# A single `(timestamps, glucose)` pair or a sequence of segment pairs.
SegmentTimestamps: TypeAlias = Sequence[Any] | np.ndarray | pd.Series | pd.Index
SegmentValues: TypeAlias = (
    Sequence[Any] | np.ndarray | pd.Series | pd.Index | torch.Tensor
)
SegmentPair: TypeAlias = tuple[SegmentTimestamps, SegmentValues]
SegmentsInput: TypeAlias = SegmentPair | Sequence[SegmentPair]

REQUIRED_PARQUET_COLUMNS: frozenset[str] = frozenset(
    {'Timestamp_List', 'Glucose_List'}
)

_MINUTES_PER_HOUR: int = 60
_NANOSECONDS_PER_SECOND: int = 1_000_000_000
_GRID_FREQ: str = f'{config_lib.SAMPLE_MINUTES}min'
_STEP_NS: int = (
    config_lib.SAMPLE_MINUTES
    * config_lib.SECONDS_PER_MINUTE
    * _NANOSECONDS_PER_SECOND
)
_NAT_NANOSECONDS: int = int(np.datetime64('NaT', 'ns').astype(np.int64))
_TIMEZONE_ERROR_TOKENS: tuple[str, ...] = (
    'tz-aware',
    'timezone',
    'utc=true',
    'cannot compare tz-naive',
)
_ISO_TZ_SUFFIX_RE: re.Pattern[str] = re.compile(
    r'\d:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)\s*$',
    re.IGNORECASE,
)

_AUGMENTATION_TYPES: tuple[str, ...] = (
    'wander',
    'compression',
    'decimation',
    'disconnection',
)
_MIN_DENSE_OBSERVATIONS: int = 200
_MIN_DISCONNECTION_OBSERVATIONS: int = 36


def _to_numpy_array(value: ArrayLike, dtype: Any = None) -> np.ndarray:
  """Converts a NumPy array, PyTorch Tensor, or sequence into a NumPy array."""
  if isinstance(value, torch.Tensor):
    value = value.detach().cpu().numpy()
  return np.asarray(value, dtype=dtype)


def _reshape_to_2d_windows(array: np.ndarray) -> np.ndarray:
  """Promotes a single `[T]` window or squeezes a trailing `[N, T, 1]` axis."""
  if array.ndim == 1:
    return array[None, :]
  if array.ndim == 3 and array.shape[-1] == 1:
    return array[..., 0]
  return array


def _validate_glucose_array(glucose: ArrayLike) -> np.ndarray:
  """Returns `glucose` as a nonempty `float32 [N, 288]` window array."""
  glucose_array = _reshape_to_2d_windows(
      _to_numpy_array(glucose, dtype=np.float32)
  )
  if glucose_array.ndim != 2 or glucose_array.shape[0] < 1:
    raise ValueError(
        'Expected a nonempty two-dimensional glucose array; got shape '
        f'{glucose_array.shape}.'
    )
  if glucose_array.shape[1] != config_lib.POINTS_PER_WINDOW:
    raise ValueError(
        'A 24-hour input grid must contain '
        f'{config_lib.POINTS_PER_WINDOW} five-minute slots; got shape '
        f'{glucose_array.shape}.'
    )
  return glucose_array


def _validate_observed_mask(
    observed: ArrayLike | None,
    glucose_array: np.ndarray,
) -> np.ndarray:
  """Returns a validated boolean observation mask matching `glucose_array`."""
  if observed is None:
    observed_mask = np.isfinite(glucose_array)
  else:
    observed_mask = _reshape_to_2d_windows(
        _to_numpy_array(observed, dtype=bool)
    )
  if observed_mask.shape != glucose_array.shape or np.any(
      observed_mask & ~np.isfinite(glucose_array)
  ):
    raise ValueError(
        'Observed positions must match glucose shape and contain finite '
        'glucose measurements.'
    )
  if np.any(observed_mask.sum(axis=1) == 0):
    raise ValueError(
        'Every window must contain at least one observed glucose measurement.'
    )
  return observed_mask


def _validate_bounded_int_start(
    value: ArrayLike | int | float,
    num_windows: int,
    field_name: str,
    upper_exclusive: int,
) -> np.ndarray:
  """Broadcasts and validates integer start values in `[0, upper_exclusive - 1]`."""
  raw = _broadcast_start_value(value, num_windows, field_name)
  if np.any(raw != np.floor(raw)) or np.any(
      (raw < 0) | (raw >= upper_exclusive)
  ):
    raise ValueError(
        f'{field_name} values must be integers in [0, {upper_exclusive - 1}].'
    )
  return raw.astype(np.int64)


def _validate_start_indices(
    start_index: StartValueLike,
    start_minute: StartValueLike,
    num_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Validates and aligns `start_index` (`[0..287]`) and `start_minute`."""
  if start_index is None and start_minute is None:
    raise ValueError(
        'Provide explicit start_index (in [0, 287]) or start_minute '
        '(in [0, 1439]) for pre-gridded CGM windows.'
    )
  idx_array: np.ndarray | None = None
  if start_index is not None:
    idx_array = _validate_bounded_int_start(
        start_index, num_windows, 'start_index', config_lib.POINTS_PER_WINDOW
    )
  min_array: np.ndarray | None = None
  if start_minute is not None:
    min_array = _validate_bounded_int_start(
        start_minute, num_windows, 'start_minute', config_lib.MINUTES_PER_DAY
    )
  if idx_array is not None and min_array is not None:
    if np.any(min_array // config_lib.SAMPLE_MINUTES != idx_array):
      raise ValueError(
          'start_index and start_minute are inconsistent; require '
          'start_minute // 5 == start_index.'
      )
    return idx_array, min_array
  if idx_array is not None:
    return idx_array, idx_array * config_lib.SAMPLE_MINUTES
  assert min_array is not None
  return min_array // config_lib.SAMPLE_MINUTES, min_array


def _broadcast_start_value(
    value: ArrayLike | int | float,
    num_windows: int,
    field_name: str,
) -> np.ndarray:
  """Broadcasts a scalar or 1D array of length `num_windows` to `float64`."""
  if isinstance(value, bool):
    raise ValueError(f'{field_name} values must be integers, not booleans.')
  if isinstance(value, (int, float, np.integer, np.floating)):
    arr = np.full(num_windows, float(value), dtype=np.float64)
  else:
    if (
        (isinstance(value, torch.Tensor) and value.dtype == torch.bool)
        or (
            isinstance(value, (np.ndarray, pd.Series, pd.Index))
            and np.asarray(value).dtype == bool
        )
        or (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and any(isinstance(item, bool) for item in value)
        )
    ):
      raise ValueError(f'{field_name} values must be integers, not booleans.')
    arr = _to_numpy_array(value, dtype=np.float64)
    if arr.ndim == 0:
      arr = np.full(num_windows, float(arr.item()), dtype=np.float64)
  if arr.shape != (num_windows,) or not np.isfinite(arr).all():
    raise ValueError(
        f'Provide one finite {field_name} value per window matching '
        f'len(glucose)={num_windows}; got shape {arr.shape}.'
    )
  return arr


def validate_cgm_windows(
    glucose: ArrayLike,
    start_index: StartValueLike = None,
    start_minute: StartValueLike = None,
    observed: ArrayLike | None = None,
) -> dict[str, np.ndarray]:
  """Validates single-day 5-minute (`[N, 288]`) CGM arrays for GlucoFM.

  Missing values are zero-filled in the returned `glucose` array and marked
  `False` in `observed` without performing any temporal interpolation. Callers
  must explicitly supply either `start_index` or `start_minute`.

  Args:
    glucose: Array or tensor of shape `[N, 288]` (also accepts 1D `[288]` for a
      single window or 3D `[N, 288, 1]`) containing raw glucose in mg/dL. If
      `observed` is `None`, non-finite entries (`NaN` or `inf`) are treated as
      unobserved.
    start_index: Optional 1D array of shape `[N]` or scalar integer in `[0,
      287]` giving the 5-minute grid step of the first slot within the day. When
      `None`, `start_minute` is required and `start_index` is floored via
      `start_minute // 5`. When both `start_index` and `start_minute` are
      provided, they must satisfy `start_minute // 5 == start_index`.
    start_minute: Optional 1D array of shape `[N]` or scalar integer in `[0,
      1439]` giving the minute of day of the first grid slot (non-multiples of 5
      are floored to the enclosing 5-minute step `start_minute // 5`). Required
      when `start_index` is `None`.
    observed: Optional boolean or float mask of shape `[N, 288]` (or 1D `[288]`
      / 3D `[N, 288, 1]`). If `None`, inferred as `np.isfinite(glucose)`.

  Returns:
    Dictionary with validated keys:
      - `'glucose'`: `np.ndarray` of shape `[N, 288]` and dtype `float32`, with
        unobserved entries set to `0.0`.
      - `'observed'`: `np.ndarray` of shape `[N, 288]` and dtype `bool`.
      - `'start_index'`: `np.ndarray` of shape `[N]` and dtype `int64`
      (`0..287`).
      - `'start_minute'`: `np.ndarray` of shape `[N]` and dtype `int64`
        (`0..1439`).

  Raises:
    ValueError: If both `start_index` and `start_minute` are `None`, or if
      shapes, finiteness, time bounds, or observation counts are invalid.
  """
  glucose_array = _validate_glucose_array(glucose)
  observed_mask = _validate_observed_mask(observed, glucose_array)
  start_idx_arr, start_min_arr = _validate_start_indices(
      start_index=start_index,
      start_minute=start_minute,
      num_windows=len(glucose_array),
  )
  return {
      'glucose': np.where(observed_mask, glucose_array, 0.0).astype(np.float32),
      'observed': observed_mask,
      'start_index': start_idx_arr,
      'start_minute': start_min_arr,
  }


def _timezone_error(field_name: str) -> ValueError:
  """Builds a consistent error for unsupported timezone-aware timestamps."""
  return ValueError(
      f'{field_name} contains timezone-aware timestamps; convert timestamps to '
      'naive local wall-clock time before calling GlucoFM.'
  )


def _timestamp_parse_error(field_name: str) -> ValueError:
  """Builds a consistent error for missing or unparsable timestamps."""
  return ValueError(f'Failed to parse one or more timestamps in {field_name}.')


def _numeric_timestamp_error(field_name: str) -> ValueError:
  """Builds a consistent error for numeric or boolean timestamp entries."""
  return ValueError(
      f'{field_name} must contain timestamp strings or datetime objects, '
      'not numeric or boolean values.'
  )


def timestamps_to_epoch_ns(
    timestamps: pd.DatetimeIndex | pd.Series,
    *,
    field_name: str = 'timestamps',
) -> np.ndarray:
  """Converts timezone-naive datetime values to `int64` epoch nanoseconds."""
  if isinstance(timestamps.dtype, pd.DatetimeTZDtype) or (
      isinstance(timestamps, pd.DatetimeIndex) and timestamps.tz is not None
  ):
    raise _timezone_error(field_name)
  return timestamps.to_numpy(dtype='datetime64[ns]').astype(np.int64)


def _is_disallowed_timestamp_scalar(item: Any) -> bool:
  """Returns True when `item` is a numeric or boolean value rather than NaN."""
  if isinstance(
      item, (bool, np.bool_, int, np.integer, complex, np.complexfloating)
  ):
    return True
  if isinstance(item, (float, np.floating)):
    return not math.isnan(float(item))
  return False


def parse_naive_timestamps(
    timestamps: Sequence[Any] | np.ndarray | pd.Series | pd.Index,
    *,
    field_name: str = 'timestamps',
    allow_nat: bool = False,
) -> pd.DatetimeIndex:
  """Parses local wall-clock timestamps and rejects timezone or numeric values.

  Args:
    timestamps: 1D sequence, array, `Series`, or `Index` of timestamp strings or
      datetime objects.
    field_name: Descriptive argument or column name used in error messages.
    allow_nat: When `False`, raises `ValueError` on missing or unparsable
      timestamps. When `True`, coerces missing or unparsable string entries to
      `NaT` while still raising `ValueError` on numeric, boolean, or
      timezone-aware values.

  Returns:
    Timezone-naive `pd.DatetimeIndex`.

  Raises:
    ValueError: If `timestamps` contains timezone-aware, numeric, or boolean
      values, or if `allow_nat` is `False` and any timestamp is missing or
      unparsable.
  """
  if isinstance(timestamps, (str, bytes)):
    raise ValueError(
        f'{field_name} must be a 1D sequence of timestamps, not a scalar.'
    )
  if isinstance(timestamps, pd.DatetimeIndex):
    if timestamps.tz is not None:
      raise _timezone_error(field_name)
    if not allow_nat and timestamps.isna().any():
      raise _timestamp_parse_error(field_name)
    return timestamps
  if isinstance(timestamps, np.ndarray) and timestamps.ndim != 1:
    raise ValueError(f'{field_name} must be 1D; got shape {timestamps.shape}.')
  if isinstance(timestamps, (np.ndarray, pd.Series, pd.Index)):
    if isinstance(timestamps.dtype, pd.DatetimeTZDtype):
      raise _timezone_error(field_name)
    if pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
      dt_index = pd.DatetimeIndex(timestamps)
      if not allow_nat and dt_index.isna().any():
        raise _timestamp_parse_error(field_name)
      return dt_index
    if pd.api.types.is_bool_dtype(
        timestamps.dtype
    ) or pd.api.types.is_integer_dtype(timestamps.dtype):
      raise _numeric_timestamp_error(field_name)

  raw_list = list(timestamps)
  for item in raw_list:
    if _is_disallowed_timestamp_scalar(item):
      raise _numeric_timestamp_error(field_name)
    if isinstance(item, datetime.datetime) and item.tzinfo is not None:
      raise _timezone_error(field_name)
    if isinstance(item, str) and _ISO_TZ_SUFFIX_RE.search(item):
      raise _timezone_error(field_name)

  if not allow_nat:
    try:
      parsed = pd.to_datetime(pd.Index(raw_list, dtype=object), format='mixed')
      dt_index = pd.DatetimeIndex(parsed)
    except (TypeError, ValueError) as err:
      if any(tok in str(err).lower() for tok in _TIMEZONE_ERROR_TOKENS):
        raise _timezone_error(field_name) from err
      raise _timestamp_parse_error(field_name) from err
    if dt_index.tz is not None:
      raise _timezone_error(field_name)
    if dt_index.isna().any():
      raise _timestamp_parse_error(field_name)
    return dt_index

  raw_series = pd.Series(raw_list, dtype=object)
  try:
    parsed_series = pd.to_datetime(raw_series, format='mixed', errors='coerce')
    if isinstance(parsed_series.dtype, pd.DatetimeTZDtype):
      raise _timezone_error(field_name)
    if any(
        isinstance(item, datetime.datetime) and item.tzinfo is not None
        for item in parsed_series.tolist()
    ):
      raise _timezone_error(field_name)
    non_empty = raw_series.notna() & raw_series.astype(str).str.strip().ne('')
    failed_values = raw_series[non_empty & parsed_series.isna()]
    if not failed_values.empty:
      utc_probe = pd.to_datetime(
          failed_values, format='mixed', utc=True, errors='coerce'
      )
      if utc_probe.notna().any():
        raise _timezone_error(field_name)
    return pd.DatetimeIndex(parsed_series)
  except (TypeError, ValueError) as err:
    if any(tok in str(err).lower() for tok in _TIMEZONE_ERROR_TOKENS):
      raise _timezone_error(field_name) from err
    raise _timestamp_parse_error(field_name) from err


def assign_greedy_grid_slots(
    rounded_ns: np.ndarray,
    ceiled_ns: np.ndarray,
    subjects: Sequence[Any] | np.ndarray | None = None,
) -> np.ndarray:
  """Assigns each reading to its rounded slot, else its ceiled slot, else NaT.

  Readings must be sorted chronologically within each contiguous subject group.
  A candidate slot is usable only when it is strictly later than the slot that
  was previously assigned to the same subject. When two readings round to the
  same grid boundary, the second reading takes its ceiled slot, which shifts
  subsequent 5-minute readings forward by one slot until a missing grid slot
  absorbs the offset. If three or more readings fall within one interval so
  neither `round` nor `ceil` advances past the previous slot, the excess
  reading receives the `NaT` integer sentinel.

  Args:
    rounded_ns: 1D `int64` array of epoch nanoseconds rounded to the grid.
    ceiled_ns: 1D `int64` array of epoch nanoseconds ceiled to the grid.
    subjects: Optional 1D sequence or array of subject identifiers grouped
      contiguously by subject. When `None`, all readings belong to one stream.

  Returns:
    1D `int64` array of assigned grid timestamps in epoch nanoseconds, holding
    the `NaT` integer sentinel for dropped readings.

  Raises:
    ValueError: If `rounded_ns`, `ceiled_ns`, or `subjects` differ in length.
  """
  nat_ns = _NAT_NANOSECONDS
  round_list = np.asarray(rounded_ns, dtype=np.int64).tolist()
  ceil_list = np.asarray(ceiled_ns, dtype=np.int64).tolist()
  if len(round_list) != len(ceil_list):
    raise ValueError(
        'rounded_ns and ceiled_ns must have equal length; got '
        f'{len(round_list)} and {len(ceil_list)}.'
    )
  subject_list = None if subjects is None else list(subjects)
  if subject_list is not None and len(subject_list) != len(round_list):
    raise ValueError(
        'subjects and rounded_ns must have equal length; got '
        f'{len(subject_list)} and {len(round_list)}.'
    )
  aligned_ns: list[int] = []
  last_subject: Any = object()
  last_time_ns = nat_ns
  for idx, (round_val, ceil_val) in enumerate(
      zip(round_list, ceil_list, strict=True)
  ):
    if subject_list is not None:
      subject_id = subject_list[idx]
      if subject_id != last_subject:
        last_subject = subject_id
        last_time_ns = nat_ns
    if last_time_ns == nat_ns or round_val > last_time_ns:
      best_time_ns = round_val
    elif ceil_val > last_time_ns:
      best_time_ns = ceil_val
    else:
      best_time_ns = nat_ns
    aligned_ns.append(best_time_ns)
    if best_time_ns != nat_ns:
      last_time_ns = best_time_ns
  return np.asarray(aligned_ns, dtype=np.int64)


def _parse_sort_and_anchor_segment_timestamps(
    timestamps: SegmentTimestamps,
) -> tuple[pd.DatetimeIndex, np.ndarray | None, int, int]:
  """Parses, sorts, and validates `< 24h` naive timestamps for one segment."""
  dt_index = parse_naive_timestamps(
      timestamps, field_name='timestamps', allow_nat=False
  )
  raw_ns = timestamps_to_epoch_ns(dt_index, field_name='timestamps')
  order: np.ndarray | None = None
  if len(raw_ns) > 1 and np.any(raw_ns[1:] < raw_ns[:-1]):
    order = np.argsort(raw_ns, kind='mergesort')
    dt_index = dt_index[order]
    raw_ns = raw_ns[order]

  window_span_ns = config_lib.POINTS_PER_WINDOW * _STEP_NS
  start_dt = dt_index[:1].round(_GRID_FREQ)
  start_time = start_dt[0]
  start_ns = int(timestamps_to_epoch_ns(start_dt, field_name='timestamps')[0])
  anchor_ns = min(int(raw_ns[0]), start_ns)
  if int(raw_ns[-1]) - anchor_ns >= window_span_ns:
    raise ValueError(
        'Single-day segment spans 24 hours or longer relative to its rounded '
        'start slot; use preprocess.preprocess_raw_cgm_dataframe to slice '
        'multi-day recordings into 24-hour windows first.'
    )
  start_idx = int(
      (start_time.hour * _MINUTES_PER_HOUR + start_time.minute)
      // config_lib.SAMPLE_MINUTES
  )
  return dt_index, order, start_ns, start_idx


def align_single_segment(
    timestamps: SegmentTimestamps,
    values: SegmentValues,
) -> tuple[np.ndarray, np.ndarray, int]:
  """Aligns one `< 24h` sequence of 1:1 naive timestamps and glucose values.

  Args:
    timestamps: Non-empty 1D sequence of timezone-naive local timestamp strings
      or datetime objects matching `values` 1:1.
    values: Non-empty 1D sequence of glucose measurements in mg/dL matching
      `timestamps` 1:1 (non-finite entries `None`, `NaN`, or `±inf` mark missing
      slots).

  Returns:
    A tuple `(grid_x, grid_m, start_idx)` where `grid_x` (`float32 [288]`) holds
    zero-filled aligned glucose values, `grid_m` (`float32 [288]`) holds the
    observation mask (`1.0` observed, `0.0` missing), and `start_idx` is the
    integer 5-minute grid step in `[0, 287]`. Readings whose rounded or
    `ceil`-shifted slot falls at index `>= 288` are dropped.

  Raises:
    ValueError: If `timestamps` and `values` are empty or differ in length,
      contain numeric, boolean, unparsable, or timezone-aware timestamps, span
      24 hours or longer, or contain zero finite glucose measurements.
  """
  if (
      timestamps is None
      or values is None
      or isinstance(timestamps, (str, bytes))
      or isinstance(values, (str, bytes))
  ):
    raise ValueError(
        'timestamps and values must be non-empty 1D sequences of equal length.'
    )
  if isinstance(timestamps, np.ndarray) and timestamps.ndim != 1:
    raise ValueError(f'timestamps must be 1D; got shape {timestamps.shape}.')
  num_timestamps = len(timestamps)
  if isinstance(values, torch.Tensor):
    raw_values = values.detach().cpu().numpy().tolist()
  elif isinstance(values, (np.ndarray, pd.Series, pd.Index)):
    raw_values = values.tolist()
  else:
    raw_values = list(values)
  if (
      num_timestamps == 0
      or not isinstance(raw_values, list)
      or num_timestamps != len(raw_values)
  ):
    raise ValueError(
        'timestamps and values must be non-empty and have equal length; '
        f'got {num_timestamps} timestamps and '
        f'{len(raw_values) if isinstance(raw_values, list) else 0} '
        'glucose values.'
    )
  try:
    glucose_arr = np.asarray(
        [
            np.nan if val is None or pd.isna(val) else float(val)
            for val in raw_values
        ],
        dtype=np.float64,
    )
  except (TypeError, ValueError) as err:
    raise ValueError(
        'values must contain numeric glucose measurements or NaN/None.'
    ) from err
  if glucose_arr.ndim != 1:
    raise ValueError(f'values must be 1D; got shape {glucose_arr.shape}.')

  dt_index, order, start_ns, start_idx = (
      _parse_sort_and_anchor_segment_timestamps(timestamps)
  )
  if order is not None:
    glucose_arr = glucose_arr[order]

  finite_mask = np.isfinite(glucose_arr)
  if not finite_mask.any():
    raise ValueError(
        'Segment must contain at least one finite glucose measurement.'
    )

  target_size = config_lib.POINTS_PER_WINDOW
  valid_dt = dt_index[finite_mask]
  valid_vals = glucose_arr[finite_mask].astype(np.float32)
  assigned_ns = assign_greedy_grid_slots(
      rounded_ns=timestamps_to_epoch_ns(valid_dt.round(_GRID_FREQ)),
      ceiled_ns=timestamps_to_epoch_ns(valid_dt.ceil(_GRID_FREQ)),
  )
  kept = assigned_ns != _NAT_NANOSECONDS
  rel_slots = (assigned_ns[kept] - start_ns) // _STEP_NS
  in_bounds = (rel_slots >= 0) & (rel_slots < target_size)
  slot_indices = rel_slots[in_bounds]
  grid_x = np.zeros(target_size, dtype=np.float32)
  grid_m = np.zeros(target_size, dtype=np.float32)
  grid_x[slot_indices] = valid_vals[kept][in_bounds]
  grid_m[slot_indices] = 1.0
  return grid_x, grid_m, start_idx


def _is_1d_sequence_like(value: Any) -> bool:
  """Returns whether `value` is a 1D non-string sequence, array, or tensor."""
  if isinstance(value, (str, bytes, Mapping)):
    return False
  if isinstance(value, (np.ndarray, torch.Tensor)):
    return value.ndim == 1
  return isinstance(value, (Sequence, pd.Series, pd.Index))


def _normalize_segments_input(segments: SegmentsInput) -> list[Any]:
  """Normalizes one `(timestamps, glucose)` pair or a sequence of pairs."""
  if (
      segments is None
      or isinstance(segments, (str, bytes, Mapping))
      or not isinstance(segments, Sequence)
      or len(segments) == 0
  ):
    raise ValueError(
        'segments must be a (timestamps, glucose) pair or a non-empty sequence '
        'of (timestamps, glucose) pairs.'
    )
  if len(segments) == 2:
    first, second = segments[0], segments[1]
    first_has_nested_seq = (
        isinstance(first, Sequence)
        and not isinstance(first, (str, bytes, pd.Series, pd.Index))
        and any(_is_1d_sequence_like(item) for item in first)
    )
    second_has_nested_seq = (
        isinstance(second, Sequence)
        and not isinstance(second, (str, bytes, pd.Series, pd.Index))
        and any(_is_1d_sequence_like(item) for item in second)
    )
    if (
        not first_has_nested_seq
        and not second_has_nested_seq
        and _is_1d_sequence_like(first)
        and _is_1d_sequence_like(second)
    ):
      return [segments]
  return list(segments)


def _align_segment_pairs(
    pairs: Sequence[Any],
    *,
    item_label: str,
) -> list[dict[str, Any]]:
  """Aligns `(timestamps, glucose)` pairs and prefixes errors with `item_label`."""
  aligned_rows: list[dict[str, Any]] = []
  for item_idx, pair in enumerate(pairs):
    if (
        isinstance(pair, (str, bytes, Mapping))
        or not isinstance(pair, Sequence)
        or len(pair) != 2
    ):
      raise ValueError(
          f'{item_label} {item_idx}: expected a (timestamps, glucose) 2-tuple.'
      )
    try:
      grid_x, grid_m, start_idx = align_single_segment(pair[0], pair[1])
    except ValueError as err:
      raise ValueError(f'{item_label} {item_idx}: {err}') from err
    aligned_rows.append({
        'grid_x': grid_x,
        'grid_m': grid_m,
        'start_idx': int(start_idx),
    })
  return aligned_rows


def _stack_aligned_rows(
    aligned_rows: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
  """Stacks aligned single-window dictionaries into validated `[N, 288]` arrays."""
  return validate_cgm_windows(
      glucose=np.stack([row['grid_x'] for row in aligned_rows], axis=0),
      start_index=np.asarray(
          [row['start_idx'] for row in aligned_rows], dtype=np.int64
      ),
      observed=np.stack([row['grid_m'] for row in aligned_rows], axis=0) > 0.5,
  )


def align_cgm_segments(segments: SegmentsInput) -> dict[str, np.ndarray]:
  """Aligns one or more timestamped `< 24h` CGM segments onto `[N, 288]` grids.

  Non-finite glucose values (`None`, `NaN`, or `±inf`) mark missing slots, and
  any trailing reading whose rounded or `ceil`-shifted slot lands at index
  `>= 288` within a `< 24h` segment is dropped.

  Args:
    segments: Either a single `(timestamps, glucose)` pair or a non-empty
      sequence of `(timestamps_i, glucose_i)` pairs. Every segment must have 1:1
      timezone-naive local wall-clock timestamps and glucose values in mg/dL
      spanning less than 24 hours from its rounded start slot.

  Returns:
    Dictionary with validated keys `'glucose'` (`float32 [N, 288]`),
    `'observed'` (`bool [N, 288]`), `'start_index'` (`int64 [N]`), and
    `'start_minute'` (`int64 [N]`).

  Raises:
    ValueError: If `segments` is empty or malformed, or if any segment violates
      the 1:1 `< 24h` timestamp contract (naming `Segment <index>: ...`).
  """
  segment_list = _normalize_segments_input(segments)
  return _stack_aligned_rows(
      _align_segment_pairs(segment_list, item_label='Segment')
  )


def validate_cgm_window_table(
    dataframe: pd.DataFrame,
    *,
    field: str = 'DataFrame',
) -> None:
  """Raises ValueError if `dataframe` is empty or lacks required columns."""
  if dataframe.empty or not REQUIRED_PARQUET_COLUMNS.issubset(
      dataframe.columns
  ):
    raise ValueError(
        f'{field} requires a non-empty single-day CGM table with columns '
        f'{sorted(REQUIRED_PARQUET_COLUMNS)}.'
    )


def _align_window_rows(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
  """Validates `dataframe` and aligns each row onto a 288-point 5-minute grid."""
  validate_cgm_window_table(dataframe, field='DataFrame')
  pairs = list(
      zip(
          dataframe['Timestamp_List'].tolist(),
          dataframe['Glucose_List'].tolist(),
          strict=True,
      )
  )
  return _align_segment_pairs(pairs, item_label='Row')


def align_dataframe_windows(dataframe: pd.DataFrame) -> dict[str, np.ndarray]:
  """Aligns all rows of a CGM window DataFrame onto `[N, 288]` arrays.

  Args:
    dataframe: DataFrame with columns `Timestamp_List` and `Glucose_List` (and
      optional `Subject_ID`).

  Returns:
    Dictionary containing validated `'glucose'` (`[N, 288]`), `'observed'`
    (`[N, 288]`), `'start_index'` (`[N]`), and `'start_minute'` (`[N]`).

  Raises:
    ValueError: If required columns are missing, the DataFrame is empty, or any
      row violates the 1:1 `< 24h` timestamp contract.
  """
  return _stack_aligned_rows(_align_window_rows(dataframe))


def read_cgm_frame(
    path: str | os.PathLike[str],
    field: str = 'parquet',
) -> pd.DataFrame:
  """Reads and validates a single-day CGM Parquet file.

  Args:
    path: Path to a single-day CGM Parquet file.
    field: Descriptive field name included in validation error messages.

  Returns:
    Reset-index DataFrame containing at least `Timestamp_List` and
    `Glucose_List`.

  Raises:
    ValueError: If `path` is empty, the table is empty, or required columns are
      missing.
  """
  path_str = os.fspath(path)
  if not path_str:
    raise ValueError(f'Path for {field} must not be empty.')
  with open(path_str, 'rb') as file_handle:
    frame = pd.read_parquet(file_handle).reset_index(drop=True)
  validate_cgm_window_table(frame, field=f'{field} ({path_str!r})')
  return frame


def _apply_wander_augmentation(
    grid_x: np.ndarray,
    grid_m: np.ndarray,
) -> np.ndarray:
  """Applies sinusoidal baseline wander to observed glucose entries."""
  seq_len = len(grid_x)
  amplitude = np.random.uniform(5.0, 15.0)
  frequency = np.random.uniform(0.5, 2.0)
  phase = np.random.uniform(0.0, 2.0 * np.pi)
  t_steps = np.arange(seq_len)
  wander_wave = amplitude * np.sin(
      2.0 * np.pi * frequency * (t_steps / seq_len) + phase
  )
  updated_x = grid_x + wander_wave * grid_m
  return (
      np.clip(
          updated_x,
          a_min=config_lib.LOW_GLUCOSE_READING_MGDL,
          a_max=config_lib.HIGH_GLUCOSE_READING_MGDL,
      )
      * grid_m
  ).astype(grid_x.dtype)


def _apply_compression_augmentation(
    grid_x: np.ndarray,
    grid_m: np.ndarray,
) -> np.ndarray:
  """Applies a transient V-shaped compression artifact to `grid_x`."""
  duration = np.random.randint(6, 13)
  start_position = np.random.randint(0, len(grid_x) - duration)
  min_multiplier = np.random.uniform(0.4, 0.7)
  half_duration = duration // 2
  drop_curve = np.linspace(
      1.0, min_multiplier, half_duration, dtype=grid_x.dtype
  )
  recover_curve = np.linspace(
      min_multiplier, 1.0, duration - half_duration, dtype=grid_x.dtype
  )
  v_shape = np.concatenate([drop_curve, recover_curve])
  grid_x[start_position : start_position + duration] *= v_shape
  return grid_x * grid_m


def _apply_pretraining_augmentations(
    grid_x: np.ndarray,
    grid_m: np.ndarray,
    config: config_lib.GlucoFmConfig,
) -> tuple[np.ndarray, np.ndarray]:
  """Applies stochastic sensor drift, compression, decimation, and dropout."""
  seq_len = len(grid_x)
  aug_types = list(_AUGMENTATION_TYPES)
  np.random.shuffle(aug_types)
  current_multiplier = 1.0
  overlap_penalty = config.aug_overlap_penalty
  for aug in aug_types:
    if aug == 'wander':
      if np.random.rand() < config.aug_wander_prob * current_multiplier:
        grid_x = _apply_wander_augmentation(grid_x, grid_m)
        current_multiplier *= overlap_penalty
    elif aug == 'compression':
      if np.random.rand() < config.aug_compression_prob * current_multiplier:
        grid_x = _apply_compression_augmentation(grid_x, grid_m)
        current_multiplier *= overlap_penalty
    elif aug == 'decimation':
      if (
          grid_m.sum() > _MIN_DENSE_OBSERVATIONS
          and np.random.rand() < config.aug_decimation_prob * current_multiplier
      ):
        offset = np.random.randint(0, 3)
        aug_mask = np.zeros_like(grid_m)
        aug_mask[offset::3] = 1.0
        grid_x = np.where(aug_mask == 1.0, grid_x, 0.0)
        grid_m = np.where(aug_mask == 1.0, grid_m, 0.0)
        current_multiplier *= overlap_penalty
    elif aug == 'disconnection':
      if (
          grid_m.sum() > _MIN_DISCONNECTION_OBSERVATIONS
          and np.random.rand()
          < config.aug_disconnection_prob * current_multiplier
      ):
        num_drops = np.random.randint(1, 4)
        for _ in range(num_drops):
          drop_length = np.random.randint(2, 13)
          start_position = np.random.randint(0, max(1, seq_len - drop_length))
          grid_x[start_position : start_position + drop_length] = 0.0
          grid_m[start_position : start_position + drop_length] = 0.0
        current_multiplier *= overlap_penalty
  return grid_x, grid_m


def _format_window_tensors(
    grid_x: np.ndarray,
    grid_m: np.ndarray,
    start_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
  """Packages aligned `[288]` window arrays as `([288, 1], [288, 1], int)`."""
  x_tensor = torch.tensor(grid_x[..., np.newaxis], dtype=torch.float32)
  m_tensor = torch.tensor(grid_m[..., np.newaxis], dtype=torch.float32)
  return x_tensor, m_tensor, start_idx


class CgmListTrainDataset(torch_data.Dataset):
  """Single-day CGM dataset with RAM grid caching and training augmentations."""

  def __init__(
      self,
      dataframe: pd.DataFrame,
      *,
      config: config_lib.GlucoFmConfig | None = None,
  ) -> None:
    """Initializes the instance.

    Args:
      dataframe: DataFrame containing `Timestamp_List` and `Glucose_List`.
      config: Optional `GlucoFmConfig` supplying augmentation probabilities;
        defaults to `GlucoFmConfig()` when `None`.
    """
    self.config = config_lib.GlucoFmConfig() if config is None else config
    self.cached_data: list[dict[str, Any]] = _align_window_rows(dataframe)
    logging.info(
        '[Train Dataset] Cached %d aligned windows in RAM.',
        len(self.cached_data),
    )

  def __len__(self) -> int:
    """Returns the number of cached single-day windows."""
    return len(self.cached_data)

  def __getitem__(
      self,
      idx: int,
  ) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Returns `(x_tensor, m_tensor, start_idx)` for one augmented window."""
    cached_item = self.cached_data[int(idx)]
    grid_x, grid_m = _apply_pretraining_augmentations(
        cached_item['grid_x'].copy(),
        cached_item['grid_m'].copy(),
        self.config,
    )
    return _format_window_tensors(grid_x, grid_m, cached_item['start_idx'])


class CgmListValDataset(torch_data.Dataset):
  """Unaugmented single-day CGM dataset for validation and inference."""

  def __init__(self, dataframe: pd.DataFrame) -> None:
    """Initializes the instance.

    Args:
      dataframe: DataFrame containing `Timestamp_List` and `Glucose_List`.
    """
    self.cached_data: list[dict[str, Any]] = _align_window_rows(dataframe)
    logging.info(
        '[Val Dataset] Cached %d unaugmented windows in RAM.',
        len(self.cached_data),
    )

  def __len__(self) -> int:
    """Returns the number of cached single-day windows."""
    return len(self.cached_data)

  def __getitem__(
      self,
      idx: int,
  ) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Returns `(x_tensor, m_tensor, start_idx)` for one unaugmented window."""
    cached_item = self.cached_data[int(idx)]
    return _format_window_tensors(
        cached_item['grid_x'], cached_item['grid_m'], cached_item['start_idx']
    )
