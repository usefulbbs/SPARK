# SPARK

**Selective NIR-XRF Fusion for Coal Gross Calorific Value Prediction**

SPARK takes paired near-infrared (NIR) and X-ray fluorescence (XRF) spectra
and predicts air-dried-basis gross calorific value. This standalone repository
contains the main model, five-fold training and evaluation, and inference.
It does not depend on files from the development workspace.

## Setup and training

Use Python 3.10 or newer and a PyTorch build for your device.

```bash
python -m pip install -r requirements.txt
python train.py --device cuda:0
```

The shell wrapper `bash run_train.sh` runs the same entry point. Relative paths
in the JSON configuration are resolved against the configuration file;
relative CLI paths are resolved against the working directory.

## Paper evaluation protocol

The comparison and ablation results in Tables 1-5 summarize five runs of
five-fold cross-validation, using data-partition seeds `42`, `456372`,
`188971`, `959616`, and `853618`. For each partition, RMSE, MAE, and R-squared
were computed from all 428 out-of-fold predictions. Each table reports the
mean and sample standard deviation across the five partition-level scores,
not across 25 individual folds.

Table 6 instead uses a single site-disjoint holdout split.

The default training command runs only the reference partition, with `42`
used for partitioning.

## Reference configuration

[config.json](config.json) contains the settings for the original
validation-selected reference run:

| Setting | Value |
|---|---|
| Target | `Qgr,ad`, standardized using each fold's fitting subset |
| Inputs | NIR: 125 channels; XRF: 768 channels; independent per-spectrum SNV |
| Splits | Shuffled outer 5-fold CV; first split of shuffled inner 10-fold CV for validation |
| Random seed | 42 for both splits and training; reset to 42 before each outer fold |
| Epochs / train / eval batch size | 150 / 16 / 64 |
| Optimizer | AdamW; initial LR `0.00025`; weight decay `0.001` |
| Dropout / gradient clipping | `0.05` / global norm `5.0` |
| Schedule | ReduceLROnPlateau on validation regression loss; factor `0.5`, patience `10`, cooldown `5`; no LR warm-up |
| Loss | Smooth L1 (`beta=1.0`) plus an auxiliary softplus ordering loss |
| Ordering loss | Projection `256 -> 16`; weight ramps to `0.005` over 20 epochs; margin `0.05`; standardized label gap `0.1` |

The reference implementation has 286,579 registered parameters.

The reference environment was Python 3.10.12, PyTorch 2.0.1+cu117, cuDNN 8.5, NumPy 1.25.1, pandas 2.1.1, and scikit-learn 1.3.0. Both reference training and fold-test inference ran on an RTX 4090.

## Outputs and inference

Each run writes to a new subdirectory of `outputs/`: configuration, split
indices, data audit, training history, checkpoints, and fold/OOF metrics.
The validation-best checkpoint minimizes validation Smooth L1, independent
of the ordering term. The epoch-100 and final checkpoints are retained for
recordkeeping; **only validation-best checkpoints are evaluated on the outer
test folds**. Read `summary.json` and `predictions_validation_selected.csv`
for the official OOF results. Those per-sample outputs are local artifacts.

```bash
python predict.py --checkpoint "outputs/<run>/best_result_fold_1.pt" \
  --data_dir data --device cpu --output outputs/predictions.csv
```

Replace `<run>` with an actual run directory. Multiple checkpoints can be
provided to average predictions on new samples. That ensemble is not the OOF
evaluation protocol.

## Code and tests

```python
from spark import SPARK, SPARKConfig

model = SPARK(SPARKConfig())
```

With `return_features=True`, the model also returns interaction diagnostics
under `nir_interaction` (NIR receives XRF) and `xrf_interaction` (XRF receives NIR).

- `spark/model.py`: standalone model and model configuration.
- `spark/data.py`, `spark/losses.py`: pairing, preprocessing, and objectives.
- `spark/training.py`, `spark/checkpoints.py`: CV, training, and checkpoint IO.
- `train.py`, `predict.py`: command-line entry points.

```bash
python -m unittest discover -s tests -v
```

