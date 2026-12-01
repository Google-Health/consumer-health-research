# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

"""Offline preprocessing from raw long-format CGM records to 24-hour windows.

`preprocess_raw_cgm_dataframe` converts raw long-format CGM tables
(`Subject_ID`, `Timestamp`, `Glucose`) into compact 24-hour window DataFrames
(`Timestamp_List`, `Glucose_List`) ready for `data.align_dataframe_windows`,
`data.CgmListTrainDataset`, `data.CgmListValDataset`, or
`embeddings.GlucoFmEmbedder`:
  1. Glucose validation and warm-up filtering: `'Low'`/`'High'` string mapping
     (`39.0`/`401.0` mg/dL), physiological range filtering (`[18.0, 600.0]`
     mg/dL), and removal of initial warm-up hours per participant.
  2. Grid alignment: greedy `round` + `ceil` slot assignment
     (`data.assign_greedy_grid_slots`).
  3. Gap segmentation: splitting across gaps exceeding `max_gap_minutes` and
     inserting `NaN` slots for shorter gaps without linear interpolation.
  4. Sliding-window extraction: slicing contiguous segments into 24-hour
     windows with configurable overlap, plus a tail-aligned `'_end'` window
     whenever a `> 24h` segment has a trailing remainder.
"""

from collections.abc import Sequence
import dataclasses
import random
from typing import Any

import numpy as np
import pandas as pd

if __package__:
  from . import config as config_lib
  from . import data as data_lib
else:
  import config as config_lib
  import data as data_lib

_LOW_GLUCOSE_STRINGS = ('Low', 'low', 'LOW')
_HIGH_GLUCOSE_STRINGS = ('High', 'high', 'HIGH')
_WINDOW_TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M'
# Temporary column added to intermediate DataFrames.
_SEGMENT_ID_COLUMN = '_segment_id'


def _coerce_glucose_series(series: pd.Series) -> pd.Series:
  """Converts a glucose Series to float, mapping 'Low'/'High' sensor strings.

  Args:
    series: Glucose readings, possibly containing sensor range strings.

  Returns:
    A float Series where 'Low' and 'High' (any of the common capitalizations)
    become 39 and 401 mg/dL, and other unparsable values become `NaN`.
  """
  if pd.api.types.is_numeric_dtype(series):
    return pd.to_numeric(series, errors='coerce').astype(float)
  replacements = dict.fromkeys(
      _LOW_GLUCOSE_STRINGS, config_lib.LOW_GLUCOSE_READING_MGDL
  ) | dict.fromkeys(_HIGH_GLUCOSE_STRINGS, config_lib.HIGH_GLUCOSE_READING_MGDL)
  mapped = pd.Series(
      [
          replacements.get(value, value) if isinstance(value, str) else value
          for value in series
      ],
      index=series.index,
      dtype=object,
  )
  return pd.to_numeric(mapped, errors='coerce').astype(float)


def _filter_valid_glucose_readings(
    readings: pd.DataFrame,
    *,
    time_col: str,
    glucose_col: str,
) -> pd.DataFrame:
  """Coerces glucose strings and retains rows within physiological bounds."""
  readings = readings.copy()
  readings[glucose_col] = _coerce_glucose_series(readings[glucose_col])
  valid_mask = (
      readings[time_col].notna()
      & readings[glucose_col].notna()
      & (readings[glucose_col] >= config_lib.MIN_PHYSIOLOGICAL_GLUCOSE_MGDL)
      & (readings[glucose_col] <= config_lib.MAX_PHYSIOLOGICAL_GLUCOSE_MGDL)
  )
  return readings[valid_mask].reset_index(drop=True)


def _filter_warmup_parsed(
    filtered: pd.DataFrame,
    *,
    warmup_hours: float,
    subject_col: str,
    time_col: str,
) -> pd.DataFrame:
  """Applies the initial warm-up cutoff per participant to valid rows."""
  if filtered.empty or warmup_hours == 0:
    return filtered
  thresholds = filtered.groupby(subject_col)[time_col].transform(
      'min'
  ) + pd.Timedelta(hours=warmup_hours)
  return filtered[filtered[time_col] >= thresholds].reset_index(drop=True)


def _align_parsed_readings(
    readings: pd.DataFrame,
    *,
    interval_minutes: int,
    subject_col: str,
    time_col: str,
) -> pd.DataFrame:
  """Sorts valid glucose rows and aligns timestamps onto the sampling grid."""
  readings = readings.sort_values([subject_col, time_col]).reset_index(
      drop=True
  )
  if readings.empty:
    return readings
  frequency = f'{interval_minutes}min'
  aligned_ns = data_lib.assign_greedy_grid_slots(
      rounded_ns=data_lib.timestamps_to_epoch_ns(
          readings[time_col].dt.round(frequency), field_name=time_col
      ),
      ceiled_ns=data_lib.timestamps_to_epoch_ns(
          readings[time_col].dt.ceil(frequency), field_name=time_col
      ),
      subjects=readings[subject_col].to_numpy(),
  )
  readings[time_col] = pd.to_datetime(aligned_ns, unit='ns')
  return readings[readings[time_col].notna()].reset_index(drop=True)


def _segment_and_fill_parsed(
    work: pd.DataFrame,
    *,
    interval_minutes: int,
    max_gap_minutes: float,
    subject_col: str,
    time_col: str,
    glucose_col: str,
) -> pd.DataFrame:
  """Segments aligned rows across large gaps and resamples smaller gaps."""
  gap_minutes = (
      work.groupby(subject_col)[time_col].diff().dt.total_seconds()
      / config_lib.SECONDS_PER_MINUTE
  )
  effective_max_gap = max(float(max_gap_minutes), float(interval_minutes))
  is_break = (gap_minutes > effective_max_gap) | gap_minutes.isna()
  work[_SEGMENT_ID_COLUMN] = is_break.groupby(work[subject_col]).cumsum()

  filled_chunks: list[pd.DataFrame] = []
  for _, group in work.groupby([subject_col, _SEGMENT_ID_COLUMN], sort=False):
    subject_id = group[subject_col].iloc[0]
    segment_id = int(group[_SEGMENT_ID_COLUMN].iloc[0])
    resampled = (
        group[[time_col, glucose_col]]
        .set_index(time_col)
        .resample(f'{interval_minutes}min', origin='start')
        .first()
        .reset_index()
    )
    resampled[subject_col] = subject_id
    resampled[_SEGMENT_ID_COLUMN] = segment_id
    filled_chunks.append(resampled)
  return pd.concat(filled_chunks, ignore_index=True)


def _has_finite_value(values: Sequence[float | None]) -> bool:
  """Returns whether `values` contains at least one finite reading."""
  return any(value is not None and np.isfinite(value) for value in values)


@dataclasses.dataclass(frozen=True)
class _WindowColumns:
  """Column names of a segmented regular-grid CGM DataFrame."""

  subject: str
  time: str
  glucose: str


@dataclasses.dataclass(frozen=True)
class _WindowSampling:
  """Geometry of the 24-hour sliding windows."""

  points_per_window: int
  min_overlap: float
  max_overlap: float


@dataclasses.dataclass(frozen=True)
class _SegmentSeries:
  """One contiguous regular-grid segment prepared for window slicing."""

  subject_id: Any
  segment_id: int
  glucose: list[float | None]
  timestamps: list[str]


def _validate_window_extraction_arguments(
    interval_minutes: int,
    min_overlap: float,
    max_overlap: float,
) -> None:
  """Raises ValueError for an invalid grid interval or overlap range."""
  if (
      interval_minutes < config_lib.SAMPLE_MINUTES
      or config_lib.MINUTES_PER_DAY % interval_minutes != 0
  ):
    raise ValueError(
        'interval_minutes must divide 1440 and be >='
        f' {config_lib.SAMPLE_MINUTES}; got {interval_minutes}.'
    )
  if not 0.0 <= min_overlap <= max_overlap < 1.0:
    raise ValueError(
        'Require 0.0 <= min_overlap <= max_overlap < 1.0; got '
        f'({min_overlap}, {max_overlap}).'
    )


def _build_segment_series(
    segment: pd.DataFrame,
    columns: _WindowColumns,
    sampling: _WindowSampling,
) -> _SegmentSeries | None:
  """Prepares one labeled segment for window slicing, or None if `< 24h`."""
  if len(segment) < sampling.points_per_window:
    return None
  return _SegmentSeries(
      subject_id=segment[columns.subject].iloc[0],
      segment_id=int(segment[_SEGMENT_ID_COLUMN].iloc[0]),
      glucose=[
          None if pd.isna(value) else float(value)
          for value in segment[columns.glucose].to_numpy()
      ],
      timestamps=segment[columns.time]
      .dt.strftime(_WINDOW_TIMESTAMP_FORMAT)
      .tolist(),
  )


def _window_record(
    series: _SegmentSeries,
    start_index: int,
    points_per_window: int,
    label: str,
) -> dict[str, Any]:
  """Returns the compact-table row of the window starting at `start_index`."""
  end_index = start_index + points_per_window
  return {
      'Subject_ID': str(series.subject_id),
      'Segment_ID': int(series.segment_id),
      'Subsegment_ID': f'{series.subject_id}_{series.segment_id}_{label}',
      'Glucose_List': series.glucose[start_index:end_index],
      'Timestamp_List': series.timestamps[start_index:end_index],
  }


def _sample_window_step(sampling: _WindowSampling, rng: random.Random) -> int:
  """Draws the number of grid points between consecutive window starts."""
  overlap = rng.uniform(sampling.min_overlap, sampling.max_overlap)
  return max(1, int(sampling.points_per_window * (1.0 - overlap)))


def _final_window_record(
    series: _SegmentSeries,
    points_per_window: int,
    window_count: int,
) -> dict[str, Any] | None:
  """Returns the window ending flush with the end of `series`, if finite."""
  final_start = len(series.glucose) - points_per_window
  if not _has_finite_value(series.glucose[final_start:]):
    return None
  return _window_record(
      series, final_start, points_per_window, label=f'{window_count}_end'
  )


def _slide_windows(
    series: _SegmentSeries,
    sampling: _WindowSampling,
    rng: random.Random,
) -> list[dict[str, Any]]:
  """Slices a segment into 24-hour windows with randomly sampled overlaps."""
  points_per_window = sampling.points_per_window
  num_points = len(series.glucose)
  records: list[dict[str, Any]] = []
  start_index = 0
  while start_index + points_per_window <= num_points:
    end_index = start_index + points_per_window
    if _has_finite_value(series.glucose[start_index:end_index]):
      records.append(
          _window_record(
              series, start_index, points_per_window, label=str(len(records))
          )
      )
    if end_index == num_points:
      break
    next_start = start_index + _sample_window_step(sampling, rng)
    if next_start + points_per_window > num_points:
      final_record = _final_window_record(
          series, points_per_window, len(records)
      )
      if final_record is not None:
        records.append(final_record)
      break
    start_index = next_start
  return records


def _extract_windows_from_labeled(
    work: pd.DataFrame,
    columns: _WindowColumns,
    sampling: _WindowSampling,
    seed: int,
) -> pd.DataFrame:
  """Slices already-labeled contiguous segments into 24-hour window records."""
  rng = random.Random(seed)
  records: list[dict[str, Any]] = []
  for _, segment in work.groupby(
      [columns.subject, _SEGMENT_ID_COLUMN], sort=False
  ):
    series = _build_segment_series(segment, columns, sampling)
    if series is not None:
      records.extend(_slide_windows(series, sampling, rng))
  return pd.DataFrame(records)


def preprocess_raw_cgm_dataframe(
    df: pd.DataFrame,
    interval_minutes: int = 5,
    warmup_hours: float = 0.0,
    max_gap_minutes: float = 60.0,
    min_overlap: float = 0.0,
    max_overlap: float = 0.0,
    seed: int = 42,
    subject_col: str = 'Subject_ID',
    time_col: str = 'Timestamp',
    glucose_col: str = 'Glucose',
) -> pd.DataFrame:
  """Runs the complete pipeline from raw CGM rows to 24-hour windows.

  Pipeline stages:
    1. Glucose validation and warm-up filtering: maps `'Low'`/`'High'` strings
       to `39.0`/`401.0` mg/dL, filters `[18.0, 600.0]` mg/dL, and removes the
       first `warmup_hours` per participant.
    2. Grid alignment: aligns timestamps via the greedy `round` + `ceil` scan
       (`data.assign_greedy_grid_slots`).
    3. Gap segmentation: splits across gaps exceeding `max_gap_minutes` and
       fills shorter gaps with `NaN` grid slots without linear interpolation.
    4. Sliding-window extraction: slices 24-hour windows into a compact
       DataFrame, appending one final tail-aligned `'_end'` window whenever a
       `> 24h` segment has a trailing remainder shorter than 24 hours.

  Args:
    df: Raw long-format CGM DataFrame.
    interval_minutes: Native sensor sampling interval in minutes (must divide
      1440, e.g. 5 or 15).
    warmup_hours: Non-negative initial warm-up hours to discard per participant
      (`0.0` by default).
    max_gap_minutes: Non-negative maximum gap in minutes bridged with `NaN`
      slots (`60.0` by default).
    min_overlap: Minimum 24-hour step overlap fraction (`0.0` by default).
    max_overlap: Maximum 24-hour step overlap fraction (`0.0` by default).
    seed: Random seed for sliding window overlap sampling.
    subject_col: Participant identifier column name.
    time_col: Timestamp column name (must be timezone-naive local time).
    glucose_col: Glucose column name.

  Returns:
    Compact 24-hour window DataFrame with columns `['Subject_ID', 'Segment_ID',
    'Subsegment_ID', 'Glucose_List', 'Timestamp_List']` ready for
    `data.align_dataframe_windows`, `CgmListTrainDataset`, or
    `CgmListValDataset`.

  Raises:
    ValueError: If `interval_minutes`, `warmup_hours`, `max_gap_minutes`, or the
      overlap bounds are invalid, or if `time_col` contains timezone-aware
      timestamps.
  """
  _validate_window_extraction_arguments(
      interval_minutes, min_overlap, max_overlap
  )
  if warmup_hours < 0:
    raise ValueError(f'warmup_hours must be non-negative; got {warmup_hours}.')
  if max_gap_minutes < 0:
    raise ValueError(
        f'max_gap_minutes must be non-negative; got {max_gap_minutes}.'
    )
  if df.empty:
    return pd.DataFrame()

  parsed = df[[subject_col, time_col, glucose_col]].copy()
  parsed[time_col] = data_lib.parse_naive_timestamps(
      parsed[time_col], field_name=time_col, allow_nat=True
  )
  valid = _filter_valid_glucose_readings(
      parsed, time_col=time_col, glucose_col=glucose_col
  )
  if valid.empty:
    return pd.DataFrame()
  filtered = _filter_warmup_parsed(
      valid,
      warmup_hours=warmup_hours,
      subject_col=subject_col,
      time_col=time_col,
  )
  if filtered.empty:
    return pd.DataFrame()
  aligned = _align_parsed_readings(
      filtered,
      interval_minutes=interval_minutes,
      subject_col=subject_col,
      time_col=time_col,
  )
  if aligned.empty:
    return pd.DataFrame()
  segmented = _segment_and_fill_parsed(
      aligned,
      interval_minutes=interval_minutes,
      max_gap_minutes=max_gap_minutes,
      subject_col=subject_col,
      time_col=time_col,
      glucose_col=glucose_col,
  )
  columns = _WindowColumns(
      subject=subject_col, time=time_col, glucose=glucose_col
  )
  sampling = _WindowSampling(
      points_per_window=config_lib.MINUTES_PER_DAY // interval_minutes,
      min_overlap=min_overlap,
      max_overlap=max_overlap,
  )
  return _extract_windows_from_labeled(segmented, columns, sampling, seed)
