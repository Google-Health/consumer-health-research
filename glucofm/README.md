# GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring

Companion codebase for the **NeurIPS 2026** paper:

> **GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring**
>
> Zechen Li, Keerthana Natarajan, Weizhi Zhang, Menglian Zhou, Simon A. Lee, Yuwei Zhang, Maxwell A. Xu, Zeinab Esmaeilpour, Flora D. Salim, Mark Malhotra, Lindsey Sunden, Shwetak Patel, Yuzhe Yang, and Ahmed A. Metwally (*NeurIPS 2026*, [arXiv:2605.30865](https://arxiv.org/abs/2605.30865))

![Overview of the GlucoFM Architecture](assets/glucofm_overview.png)

## Overview

Continuous glucose monitoring (CGM) captures high-frequency longitudinal traces of human glycemic regulation that are central to metabolic phenotyping and personalized health research. However, real-world CGM recordings combine slow circadian baselines with rapid postprandial and activity-driven excursions, while exhibiting irregular sampling intervals, sensor drift, and frequent signal dropouts.

**GlucoFM** is a self-supervised foundation model for 24-hour CGM time series that learns transferable physiological representations directly from irregularly sampled, partially missing glucose traces without interpolating across sensor gaps:

1. **Decomposition into State and Event** (`PhysioStatsBlock`, `LearnableGaussianFilter`). Each window is standardized over its observed readings. A causal Gaussian filter with a learnable bandwidth then splits the signal into a smooth trend (`State`) and a fast residual (`Event`), and the rate of change is computed between observed readings.
2. **Hourly tokens from two streams, with the time of day** (`PhysioUnifiedEmbedder`, `CircularTimeEmbedding`). For each hour, a State tokenizer and an Event tokenizer (64 dimensions each) combine convolutional features of the waveform, differences between consecutive observed readings, and summary statistics. The two streams are fused into one 128-dimensional token per hour, and a gated embedding of the time of day is added, which provides circadian time-of-day context from the start time of the window.
3. **Pretraining with two objectives** (`SharedContextEncoder`, `SharedPredictor`). A 3-layer Transformer encoder (`d_model = 128`, `n_heads = 4`, `d_ff = 256`) with 1D rotary position embeddings aggregates context over the observed hours. In *Masked Contextual Representation (MCR)*, a predictor reconstructs the latent representations that an exponential-moving-average (EMA) teacher produces for the masked hours. In *Temporal Dynamics (TD)*, the model predicts the State and Event tokens of the next hour from those of the current hour.

## Repository Structure

```text
glucofm/
├── LICENSE                     # Full open-source license text
├── README.md                   # Overview, input formats, pretraining, and embedding guide
├── requirements.txt            # Runtime Python dependencies
├── __init__.py                 # Package exports
├── config.py                   # Grid constants and GlucoFmConfig
├── data.py                     # 1:1 segment aligner, [N, 288] validation, and datasets
├── preprocess.py               # Greedy round+ceil alignment, gap segmentation, and 24-hour windowing
├── model.py                    # Dual-stream GlucoFM architecture (GlucoFmEncoder, PhysioCgmModel)
├── embeddings.py               # Checkpoint loading and frozen window embedding extraction API
├── pretrain.py                 # Self-supervised MCR + TD pretraining losses and driver
├── extract_embeddings.py       # File-to-file window embedding extraction helpers
├── extract_embeddings_main.py  # Command-line interface for saving window embeddings
├── assets/
│   └── glucofm_overview.png    # Architectural overview diagram
└── colab/
    └── extract_embeddings.ipynb  # Interactive tutorial on synthetic CGM data
```

## Installation

Requires Python 3.10 or newer. Create a clean virtual environment and install the runtime dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r glucofm/requirements.txt
```

Run Python commands from the parent directory of `glucofm/` (or add that parent directory to `PYTHONPATH`) so that `import glucofm` resolves cleanly.

## Loading Pretrained Model Weights

This repository provides the companion source code for GlucoFM and does not redistribute pretrained model weights or clinical datasets inside the repository. Released pretrained weights use the standard Hugging Face format (`model.safetensors` accompanied by an optional `config.json`) containing only the online encoder (`GlucoFmEncoder`: `context_encoder`, `embedder`, `gaussian_filter`, and `mask_token`; `464,465` / `~0.46M` parameters) used for window embedding extraction, without `SharedPredictor` (`predictor`) or other pretraining-only modules.

Once you have obtained a local Hugging Face weights directory (for example, via `huggingface_hub.snapshot_download`) or a `model.safetensors` file with a sibling `config.json`, you can load the frozen encoder either by passing the directory or file path directly or by setting the `GLUCOFM_WEIGHTS_PATH` environment variable:

```python
import os
from glucofm import embeddings

# Option 1: Pass a local Hugging Face model directory (containing
# model.safetensors and config.json) or a direct .safetensors file path.
embedder = embeddings.GlucoFmEmbedder.from_checkpoint(
    checkpoint='/path/to/glucofm_weights',  # or '/path/to/glucofm_weights/model.safetensors'
    device='cpu',
)

# Option 2: Set GLUCOFM_WEIGHTS_PATH and call from_checkpoint() with no path.
os.environ['GLUCOFM_WEIGHTS_PATH'] = '/path/to/glucofm_weights'
embedder = embeddings.GlucoFmEmbedder.from_checkpoint(device='cpu')
```

## Input Data Formats

Every input window spans **24 hours on a 5-minute grid (`288` slots)** in units of **`mg/dL`**, with a 1:1 correspondence between each glucose reading and its timezone-naive local timestamp.

### 1. Raw Multi-Day CGM DataFrames (`preprocess.preprocess_raw_cgm_dataframe`)

Converts irregular multi-day CGM records (`Subject_ID`, timezone-naive `Timestamp`, and `Glucose` in `mg/dL`) into a DataFrame of 24-hour windows (`Timestamp_List` and `Glucose_List` per row) ready for both pretraining and embedding extraction. Supports 5-minute (`interval_minutes=5`) and 15-minute (`interval_minutes=15`) sensors and splits segments at gaps longer than `max_gap_minutes=60.0`. By default, `min_overlap=0.0` and `max_overlap=0.0` extract non-overlapping 24-hour windows; pass `min_overlap=0.2, max_overlap=0.8` to sample overlapping 24-hour windows (`20%`–`80%` overlap) for self-supervised pretraining.

### 2. Pretraining Window Tables (`pretrain.pretrain_from_tables`, `data.CgmListTrainDataset`, `data.CgmListValDataset`)

Accepts `.parquet` files or DataFrames with `Timestamp_List` and `Glucose_List` columns (`Subject_ID` optional), where each row holds a `< 24h` sequence of paired timezone-naive local timestamps and glucose readings (`mg/dL`, with `None` or `NaN` for missing slots). During training, `CgmListTrainDataset` aligns rows onto the 288-point 5-minute grid and applies stochastic sensor augmentations configured in `GlucoFmConfig`.

### 3. Window Embedding Extraction Inputs (`embeddings.py`, `extract_embeddings.py`)

- **Format A — `< 24h` `(timestamps, glucose)` Segments (`GlucoFmEmbedder.embed_segments`, `data.align_cgm_segments`)**: Accepts one `(timestamps, glucose)` pair or a sequence of pairs (`< 24h` each), aligned onto the 288-point 5-minute grid via `data.assign_greedy_grid_slots`.
- **Format B — 24-Hour Window `.parquet` Files or DataFrames (`data.read_cgm_frame`, `data.align_dataframe_windows`)**: Uses the same `Timestamp_List` and `Glucose_List` table format as pretraining.
- **Format C — Pre-Aligned `[N, 288]` Arrays, `.npz` Archives, and `.npy` Files (`GlucoFmEmbedder.embed_windows`, `data.validate_cgm_windows`)**: Accepts `glucose` (`float32` `[N, 288]`), optional `observed` (`bool` `[N, 288]`), and a **required** explicit circadian offset (`start_index` in `[0, 287]` or `start_minute` in `[0, 1439]`, where `start_index = start_minute // 5`; pass `--start_minute` on the CLI when loading bare `.npy` files or `.npz` archives without start fields).

Key preprocessing and alignment rules:

- In `preprocess.preprocess_raw_cgm_dataframe`, `'Low'` and `'High'` strings become `39.0` and `401.0` `mg/dL`, and values outside `[18.0, 600.0]` `mg/dL` are removed.
- Missing slots are zero-filled and tracked via a boolean observation mask; gaps are never interpolated.
- Under `round('5min')` + `ceil('5min')` grid alignment, when two readings round to the same 5-minute slot, the later reading takes the next slot (shifting subsequent regular readings until the next missing slot), a third reading within the same 5-minute interval is dropped, and any reading landing beyond slot `287` is dropped.
- When a contiguous multi-day segment exceeds 24 hours with a remainder, `preprocess.preprocess_raw_cgm_dataframe` appends one tail-aligned 24-hour window (`'_end'`) that overlaps its predecessor.

## Self-Supervised Pretraining

```python
from glucofm import config, embeddings, pretrain

cfg = config.GlucoFmConfig(epochs=120, batch_size=128)
model, history_df = pretrain.pretrain_from_tables(
    train_data='/path/to/train_windows.parquet',
    val_data='/path/to/val_windows.parquet',  # optional; pass None when unavailable
    output_dir='/path/to/output_run',
    device='cuda',
    config=cfg,
)

embedder = embeddings.GlucoFmEmbedder.from_checkpoint(
    checkpoint='/path/to/output_run/final_checkpoint',
    device='cpu',
)
```

When `output_dir` is provided, `pretrain.pretrain_from_tables` writes:

- `final_checkpoint/`: Hugging Face encoder checkpoint directory (`model.safetensors` and `config.json`) saved at the end of training.
- `best_val_checkpoint/`: Hugging Face encoder checkpoint directory (`model.safetensors` and `config.json`) with the lowest validation loss (**written only when `val_data` is provided**).
- `training_history.csv`: Per-epoch training and validation losses alongside learned Gaussian bandwidths (`student_sigma`, `teacher_sigma`).
- `resume_state.pth`: Full training state (`PhysioCgmModel`, optimizer, LR scheduler, GradScaler, epoch, step, and history) used automatically to resume a run targeting the same `output_dir` (raising `RuntimeError` if corrupted or incompatible).

For custom datasets or training loops, `pretrain.initialize_pretraining` and `pretrain.train_pretraining` expose the two-step pretraining API directly.

## Extracting Window Embeddings

`GlucoFmEmbedder` extracts 128-dimensional **window embeddings** (`float32` `[N, 128]`), computed via global average pooling over observed hours (the mean of the hourly `context_encoder` tokens across hours that contain at least one observed reading; each validated window requires at least one observed reading):

```python
import numpy as np
from glucofm import config, embeddings

embedder = embeddings.GlucoFmEmbedder.from_checkpoint(
    checkpoint='/path/to/glucofm_weights',
    device='cpu',
)

# From one or multiple < 24h (timestamps, glucose) segments:
segment_embeddings = embedder.embed_segments(
    (['2025-01-01 08:01:00', '2025-01-01 08:04:40', '2025-01-01 08:09:30'], [104.0, 110.0, 116.0]),
)  # float32 [1, 128]

# From pre-gridded [N, 288] 5-minute arrays with an explicit start_minute:
glucose = np.full((4, config.POINTS_PER_WINDOW), 112.0, dtype=np.float32)
glucose[:, 24:36] = np.nan
window_embeddings = embedder.embed_windows(glucose=glucose, start_minute=360)  # float32 [4, 128]
```

To extract window embeddings directly from a `.parquet`, `.npz`, or `.npy` file from the command line:

```bash
python3 -m glucofm.extract_embeddings_main \
  --checkpoint_path=/path/to/glucofm_weights \
  --input_path=/path/to/input_windows.parquet \
  --output_path=/path/to/window_embeddings.npy
```

For an interactive end-to-end walkthrough — covering loading pretrained weights, aligning `< 24h` `(timestamps, glucose)` segments, extracting window embeddings from `[N, 288]` arrays, and preprocessing multi-day raw CGM DataFrames — see **[`colab/extract_embeddings.ipynb`](colab/extract_embeddings.ipynb)**.

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@article{li2026glucofm,
  title={{GlucoFM}: A Dual-Stream Foundation Model for Continuous Glucose Monitoring},
  author={Zechen Li and Keerthana Natarajan and Weizhi Zhang and Menglian Zhou and Simon A. Lee and Yuwei Zhang and Maxwell A. Xu and Zeinab Esmaeilpour and Flora D. Salim and Mark Malhotra and Lindsey Sunden and Shwetak Patel and Yuzhe Yang and Ahmed A. Metwally},
  journal={arXiv preprint arXiv:2605.30865},
  year={2026},
  url={https://arxiv.org/abs/2605.30865}
}
```

## License

Copyright 2026 Google LLC

Use of this source code is governed by the BSD 3-Clause license that can be found in [`LICENSE`](LICENSE) or at [https://developers.google.com/open-source/licenses/bsd](https://developers.google.com/open-source/licenses/bsd).

## Disclaimers

This is not an officially supported Google product.

> NOTE: The content of this research code repository (i) is not intended to be a medical device; and (ii) is not intended for clinical use of any kind, including but not limited to diagnosis or prognosis.
