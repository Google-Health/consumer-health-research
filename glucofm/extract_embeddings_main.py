# Copyright 2026 Google LLC
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file or at
# https://developers.google.com/open-source/licenses/bsd

r"""Command-line binary for extracting frozen GlucoFM window embeddings."""

from collections.abc import Sequence

from absl import app
from absl import flags

if __package__:
  from . import config as config_lib
  from . import embeddings as embeddings_lib
  from . import extract_embeddings as extract_embeddings_lib
else:
  import config as config_lib
  import embeddings as embeddings_lib
  import extract_embeddings as extract_embeddings_lib

_CHECKPOINT_PATH = flags.DEFINE_string(
    'checkpoint_path',
    '',
    'Path to a GlucoFM pretrained weights directory (containing '
    'model.safetensors) or .safetensors file; defaults to '
    'config.get_default_weights_path() when unset.',
)
_INPUT_PATH = flags.DEFINE_string(
    'input_path',
    None,
    'Path to input .parquet table, .npz archive (with `glucose` key), or '
    '.npy array.',
    required=True,
)
_OUTPUT_PATH = flags.DEFINE_string(
    'output_path',
    None,
    'Destination .npy file path for the extracted window embeddings.',
    required=True,
)
_BATCH_SIZE = flags.DEFINE_integer(
    'batch_size',
    embeddings_lib.DEFAULT_BATCH_SIZE,
    'Mini-batch size for model inference.',
    lower_bound=1,
)
_DEVICE = flags.DEFINE_string(
    'device',
    'cpu',
    'PyTorch device string (for example, `cpu` or `cuda`).',
)
_START_MINUTE = flags.DEFINE_integer(
    'start_minute',
    None,
    'Minute of day in [0, 1439] of slot 0 for .npy arrays or .npz archives '
    'that omit start_index and start_minute.',
    lower_bound=0,
    upper_bound=1439,
)


def main(argv: Sequence[str]) -> None:
  """Runs GlucoFM window embedding extraction with command-line flag values."""
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  resolved_ckpt = (
      _CHECKPOINT_PATH.value.strip() or config_lib.get_default_weights_path()
  )
  if not resolved_ckpt:
    raise app.UsageError(
        'Provide a non-empty --checkpoint_path or set '
        f'${config_lib.DEFAULT_WEIGHTS_ENV_VAR}.'
    )
  extract_embeddings_lib.run_embedding_extraction(
      checkpoint_path=resolved_ckpt,
      input_path=_INPUT_PATH.value,
      output_path=_OUTPUT_PATH.value,
      batch_size=_BATCH_SIZE.value,
      device=_DEVICE.value,
      start_minute=_START_MINUTE.value,
  )


if __name__ == '__main__':
  app.run(main)
