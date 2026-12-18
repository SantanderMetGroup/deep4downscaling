# Training tracker

Training is monitored with the file-based tracker of the library
(`deep4downscaling.utils.tracker`, driven by `deep4downscaling.utils.monitors`). It only
writes CSV files and PNG figures to `id_dir/outputs/tracker/`, so runs can be inspected and
compared without any server. It is configured with the `tracker` block of the training
recipe; without the block nothing is monitored.

MLflow is not supported any more: a recipe with an `Mlflow` block is rejected by
`d4d-train`.

## Configuration

```yaml
tracker:
  compute_diagnostics_every_n_epochs: 10

  metrics:
    default:                                     # applied to every predictand
      - rmse
      - [Mean, bias]
      - {diagnostic: bias, index: Mean, abs: true}
      - [Mean, relbias]
      - {diagnostic: bias, index: Mean, abs: true, space: model, group: true}
    pr:                                          # added for pr only
      - [P98, bias]
      - {diagnostic: bias, index: R01, name: wetday_bias}

  maps:
    num_dates: 3
    seed: 42
    diff: true
    cmap: YlGnBu
```

| Key | Default | Meaning |
| --- | --- | --- |
| `compute_diagnostics_every_n_epochs` | none | Compute metrics and maps every n epochs (first at epoch n). Without it, only the losses are written |
| `metrics` | none | Per-gridpoint diagnostics, see below |
| `maps` | none | Ground truth vs prediction maps, see below |
| `func_module`, `func_name` | `deep4downscaling.core.downscalers.downscaler`, `Downscaler` | Downscaler used to predict the validation period |

The losses are written every epoch. Metrics and maps need a `validation_period`, an explicit
`data.load_in_memory` key, and a prediction of the whole validation period with the
current weights; the tracker builds a downscaler for it (from a placeholder checkpoint,
`outputs/models/modelPlaceholder_monitor.pt`). For models that are not called as
`model(x, f)`, set `func_module` and `func_name` to the model's downscaler, for example:

```yaml
tracker:
  func_module: deep4downscaling.core.downscalers.downscaler_song_unet_det
  func_name: SongUNetDetDownscaler
```

### Metric entries

Each entry of `metrics.default` or of a per-variable list takes one of three forms:

| Form | Example | Meaning |
| --- | --- | --- |
| Name | `rmse` | Diagnostic computed on the target and prediction fields |
| `[index, diagnostic]` | `[Mean, bias]` | Diagnostic of an index (for example the bias of the time mean) |
| Dict | `{diagnostic: bias, index: Mean, abs: true}` | The only form with the options below |

| Dict key | Default | Meaning |
| --- | --- | --- |
| `diagnostic` | required | Diagnostic name |
| `index` | none | Index name |
| `abs` | `false` | Take `abs(field)` per gridpoint before the min/mean/max reduction, so the mean is a mean absolute error and positive and negative errors do not cancel |
| `space` | `physical` | `model` computes the diagnostic on the normalized fields (operator and normalizer of the predictands applied), so errors are dimensionless and comparable across variables. Entries with a threshold index (`R01`, `R20`, `Rx1day`, `SDII`, `P98Wet`) are skipped there |
| `group` | `false` | Draw one combined panel with every variable instead of one panel per variable; meaningful with `space: model` |
| `name` | built from the entry | Display and file name |

The default name is `<index>_<diagnostic>` (or `<diagnostic>`), prefixed with `abs_` when
`abs: true` and with `model_` when `space: model`.

For each entry the tracker computes the per-gridpoint field (the diagnostic is called with
`spatial=True`), drops non-finite values, and stores three numbers per epoch: the minimum,
mean and maximum over gridpoints. Fields are never stored.

### Available diagnostics and indices

Diagnostics and indices are functions of `deep4downscaling.utils.diagnostics`.

| Diagnostic | Formula | Needs an index |
| --- | --- | --- |
| `rmse` | root mean squared error over time | no |
| `bias` | `index(prediction) - index(target)` | yes |
| `biasAbs` | `abs(index(prediction) - index(target))` | yes |
| `relbias` | `(index(prediction) - index(target)) / index(target) * 100` | yes |
| `relbiasAbs` | `abs(index(prediction) - index(target)) / index(target) * 100` | yes |

| Index | Meaning |
| --- | --- |
| `Mean` | Mean over time |
| `median` | Median over time |
| `P01`, `P02`, `P98`, `P99` | 1st, 2nd, 98th and 99th percentiles over time |
| `R01` | Number of wet days (`>= 1` mm) |
| `R20` | Number of very heavy precipitation days (`>= 20` mm) |
| `Rx1day` | Maximum daily value over wet days |
| `SDII` | Simple daily intensity index (mean over wet days) |
| `P98Wet` | 98th percentile of wet days |
| `lag1autocorr` | Lag-1 autocorrelation over time |

`relbias` and `relbiasAbs` are infinite where the target index is 0; those gridpoints are
dropped.

### Maps

| Key | Default | Meaning |
| --- | --- | --- |
| `num_dates` | `3` | Number of validation dates plotted |
| `seed` | `42` | Seed of the date selection; the same dates are used at every diagnostic epoch |
| `diff` | `true` | Add a prediction minus ground truth panel (colour scale symmetric around 0) |
| `cmap` | `YlGnBu` | Matplotlib colormap: one name for all variables, or a `{variable: colormap}` mapping (variables left out use `YlGnBu`) |
| `set_extent` | `false` | Ignored |

One figure is written per date, with one row per target variable. In each row, ground truth
and prediction share one colour scale.

```yaml
  maps:
    cmap:
      pr: YlGnBu
      tasmax: RdYlBu_r
```

## Files written

```
outputs/tracker/
  losses.csv                     # epoch, train_loss, val_loss and the loss terms (rewritten every epoch)
  metric_<name>_<var>.csv        # epoch, min, mean, max (one row per diagnostic epoch)
  epoch_0010/
    loss_curve.png               # losses up to this epoch
    loss_components.png          # terms of the loss up to this epoch (losses with terms only)
    evolution_<name>_<var>.png   # min-max line and mean marker per diagnostic epoch
    group_<name>.png             # combined panel of `group: true` entries
    map_<YYYY-MM-DD>.png         # ground truth vs prediction (and difference), one row per variable
  epoch_0020/
    ...
```

At the start of training, the rows with `epoch` greater than or equal to the first epoch to
train are removed from every `metric_*.csv`, and the `epoch_XXXX/` folders of those epochs
are deleted. A run from scratch into an existing run directory therefore starts from metric
files with only the header and no `epoch_XXXX/` folder. A resumed run keeps the records up
to the checkpoint epoch and computes the diagnostics on the same epochs as an uninterrupted
run. Only folders named exactly `epoch_` plus four digits, directly inside
`outputs/tracker/`, are deleted.

The diagnostics do not change the training: the Python, NumPy, PyTorch and CUDA random
states are saved before they run and restored afterwards, so they do not shift the random
stream of the training, even when the prediction samples (e.g. `NLLBerGammaLoss` models).

Training-time metrics (`training_params.metrics`, see [Training](training.md#training-time-metrics))
are written separately, to `outputs/models/<model_save_name>_metrics.csv`.

## Reading the outputs

The CSV files are plain tables:

```python
import pandas as pd

losses = pd.read_csv("outputs/tracker/losses.csv")
rmse = pd.read_csv("outputs/tracker/metric_rmse_tasmax.csv")
best_epoch = losses.loc[losses["val_loss"].idxmin(), "epoch"]
```

- `losses.csv` has one row per epoch; `val_loss` is empty without validation. Losses made of
  several terms add one `train_<term>` and one `val_<term>` column per term: `accuracy` and
  `spread` for `CRPSLoss`; `field_accuracy`, `field_spread`, `spectral_accuracy` and
  `spectral_spread` for `CRPSSpectralLoss`. `CGANTrainer` adds four training columns
  (`train_g_recon`, `train_g_adv`, `train_d_real`, `train_d_fake`), see
  [Train a conditional GAN](../how-to/cgan.md#4-read-the-losses). Other runs keep the three
  columns.
- In `metric_*.csv`, `mean` is the spatial mean of the diagnostic; `min` and `max` show its
  spread across gridpoints. With `abs: true` the mean is a mean absolute error. A resumed
  run does not write the rows of an epoch a second time.
- The latest `epoch_XXXX/` folder holds the most recent figures; earlier folders let you
  compare maps of the same dates across training.

## Related

- [Training](training.md)
- [Logging](logging.md)
- [Utilities API](../api/utils.md)
