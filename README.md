# CAFAD (Context-Aware Flight Anomaly Detection)

CAFAD detects anomalous flights and identifies the trajectory segments that triggered each alarm. The Dual model gives each expert direct access to raw observations. A learned gate combines point and window scores within each segment. A flight context network then adjusts each segment score using the other segments of the same flight.

Run all commands from the project root, which contains `main.py`.

## Code overview

| Task | Entry points | Purpose |
|---|---|---|
| Command line and outputs | [main.py](main.py), [src/app](src/app/) | Parse arguments, assign run IDs, check upstream manifests, and publish results. |
| Data preparation | [preprocess](src/modules/preprocess/), [split](src/modules/split/) | Preprocess and repair trajectories, then divide them into training, validation, and test sets. |
| Segmentation and routing | [segment](src/modules/segment/), [group](src/modules/group/), [inject](src/modules/inject/) | Partition trajectories, merge short segments, assign segments to experts, and load labels. |
| Expert models | [segment_decoder.py](src/modules/train/segment_decoder.py), [mixer.py](src/modules/train/mixer.py), [segment_decoder_training.py](src/modules/train/segment_decoder_training.py) | Forecast future observations, extract local evidence, classify overlapping windows, and combine scores with a segment gate. |
| Flight-level fusion | [oof.py](src/modules/train/oof.py), [flight_context.py](src/modules/train/flight_context.py) | Generate out-of-fold scores and fit the flight context network. |
| Evaluation | [calibrate](src/modules/calibrate/), [detect](src/modules/detect/), [evaluate](src/modules/evaluate/) | Set thresholds on the validation set, score the test set, and report flight and segment metrics separately. |
| Baselines | [src/compare/main.py](src/compare/main.py) | Run `python -m src.compare.main` using the [daily settings for Table 3 and Fig. B2](src/compare/README.md). |
| Batch scheduling | [scripts/oof24_pool.py](scripts/oof24_pool.py), [scripts/oof24_single.py](scripts/oof24_single.py) | Schedule and verify runs for the multi-expert and single-expert models. |

### Five-fold training

We divide the full training set into five folds, keeping all segments from the same source trajectory together. All experts share these fold assignments. Each expert trains five times on four folds to score the held-out fold, then once on its full training set. The flight context network learns only from out-of-fold scores. Validation and testing use the experts trained on the full training set.

The seven-expert configuration requires 42 expert training jobs. The single global expert requires six. In the single-expert configuration, the Mixer is bidirectional for all segments and the forecasting branch remains causal.

## Environment and data

1. Create a Python environment and install a PyTorch build compatible with your hardware. Run `python -m pip install -r requirements.txt` to install the remaining dependencies. The requirements file does not pin every package version.
2. Copy `.env.example` to `.env` in the project root. Set `nproc` and `data_proc_usage` to match your machine's CPU resources. The Rust components for preprocessing, segmentation, and injection require Cargo. Their source files, lockfiles, and embedded resources are included.
3. Download the [daily SJ-SA archives for May 21–27, 2024](https://github.com/Faniche/cafad-rebuild/releases/tag/sj-sa-2024-05) from GitHub Releases. Follow the [data guide](data/README.md) to extract and verify the CSV files. After extraction, the raw reports still require preprocessing, trajectory repair, and partitioning.
4. The paper experiments use the `inject` manifests listed in [oof24_inputs.json](configs/oof24_inputs.json). Prepare the corresponding `data/experts/` directories, upstream manifests, and Parquet files. Check that the paths and file hashes match the manifests. These experiments derive labels from repair states and require `label_origin=repair_state_minus_one` and `synthetic_injection=false`. Synthetic injection produces different inputs.

The repository excludes generated manifests, model weights, run logs, caches, and local `.env` settings.

## Run the main model for one day

The following Bash example uses the selected May 21 configuration and one visible GPU with BF16 support. You can run it directly once the input artifacts are ready, without repeating the hyperparameter search.

```bash
INPUT=data/4_inject/adsbrawdata_0521_repair_labels_first_ms/observed-high3-21/manifest.json
python main.py --console --seed 42 -m train --input "$INPUT" --gpus 0 \
  --method segment-decoder --ablation mixer-gate-raw --flight-fusion oof \
  --component-ablation none --segment-evidence --window-classifier --overlap-points \
  --v2-width 32 --v2-stride 4 --patch-size 16 --d-model 256 \
  --branch-layers 6 --branch-heads 8 --bidirectional-height-bands 2 \
  --classification-weight 1 --point-loss-weight 0.25 --pair-weight 0 \
  --screen-artifact-policy keep --adaptive-first-batch 4096 \
  --batch-size 256 --micro-batch-size 256 --precision bf16 --epochs 64 \
  --dropout 0.325 --learning-rate 0.0002 --weight-decay 0.001
```

Run the next three commands one at a time. After training, set `TRAIN` to the path of the resulting `manifest.json`. After calibration, set `CALIBRATE` to the calibration manifest. After detection, set `DETECT` to the detection manifest.

```bash
python main.py --console --seed 42 -m calibrate --input "${TRAIN:?}" --gpus 0 --decision auto --flight-fpr-cap 0.05
python main.py --console --seed 42 -m detect --input "${CALIBRATE:?}" --gpus 0 --split test
python main.py --console --seed 42 -m evaluate --input "${DETECT:?}"
```

The false alarm budget applies to normal flights in the validation set. The evaluation output file `data/metrics_by_flight_budget.parquet` reports the observed flight and segment metrics for the 1%, 5%, and 10% budgets.

## Included scripts

The `scripts/` directory contains seven `oof24_*.py` entry points and modules, along with `dual_pool.py` and `ablation19_cache.py`.

Five additional files support the earlier Dual experiments listed below. These are `args.json`, `baseline.json`, `tune20_scheduler.py`, `dual_idle.py`, and `scheduler.py`.

## Earlier Dual experiments

| Directory | Purpose |
|---|---|
| [tune20](work/tune20/) | Search one hyperparameter at a time on May 21, using the number of correctly classified validation segments to select each value. The five-fold workflow uses its own selection criteria. |
| [high3-21](work/high3-21/) | Prepare labels and train four low-altitude experts and three high-altitude experts grouped by time of day on May 21. Compare fusion methods and explore separate thresholds for segments and flights. |
| [daily21](work/daily21/) | Reuse the earlier settings and grouping scripts to train and evaluate a separate model for each day from May 22 to 27. The minimum number of training segments per high-altitude group was reduced from 4,000 to 3,500. |

These directories contain only scripts and configuration files. If you already have the inputs listed in `configs/oof24_inputs.json`, you can skip these earlier experiments and run the five-fold workflow directly. The intermediate files and model weights from those experiments are excluded. The preparation script `observed_labels.py` assumes specific dates and sample counts.

## File integrity

The repository excludes legacy upload and release scripts, tests, manuscript files, historical archives, virtual environments, and build directories.

Run `sha256sum -c SHA256SUMS` from the project root to verify the source files, configurations, and resources listed in `SHA256SUMS`. The checksum list excludes this README and the checksum file itself.
