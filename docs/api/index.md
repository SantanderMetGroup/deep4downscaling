# API reference

The API reference is **auto-generated from docstrings** in the source code. When you update a function's docstring, the reference updates automatically on the next docs build.

Most users only need the [command-line interface](cli.md) and the recipes. The Python API documents what recipes refer to by `module` and `name` (trainers, downscalers, models, losses, ...) and the building blocks for extending the library.

## Package layout

```
deep4downscaling/
├── cli/                  # Console commands: create, inspect, train, downscale, explain
├── core/
│   ├── datasets/         # NetCDF to Zarr conversion (DatasetWriter)
│   ├── pydatasets/       # PyTorch datasets over Zarr stores
│   ├── trainers/         # Base and model-specific trainers
│   ├── downscalers/      # Base and model-specific downscalers (inference)
│   └── explainers/       # Input attribution: gradient, ASM and SDM
├── deep/
│   ├── models/           # Architectures: cnn/, vit/, unet/, diffusion/, blocks.py
│   ├── loss/             # Loss functions
│   ├── preprocessing/    # InputNormalizer
│   ├── utils.py          # Checkpoints, EMA, dataset helpers
│   ├── schedulers.py     # Learning-rate schedules
│   └── postprocessors.py # Model output to prediction
├── utils/                # Zarr I/O, dates, diagnostics, tracker, logging, ...
└── viz/                  # Maps and power spectral density plots
```

## Public API policy

The following are considered **stable public API**:

| Module | Key exports |
| --- | --- |
| `deep4downscaling.core.datasets.dataset` | `DatasetWriter` |
| `deep4downscaling.core.pydatasets.pydataset` | `PyDataset` |
| `deep4downscaling.core.pydatasets.pydataset_resdiff` | `ResDiffPyDataset`, `pool_residual_norm` |
| `deep4downscaling.core.pydatasets.pydataset_multi` | `MultiSourceDataset`, `merge_source_block` |
| `deep4downscaling.core.trainers.trainer` | `Trainer` |
| `deep4downscaling.core.trainers.trainer_*` | `EnsembleTrainer`, `CGANTrainer`, `SongUNetDetTrainer`, `CPMGEMTrainer`, `ResDiffTrainer` |
| `deep4downscaling.core.downscalers.downscaler` | `Downscaler` |
| `deep4downscaling.core.downscalers.downscaler_*` | `SongUNetDetDownscaler`, `CPMGEMDownscaler`, `ResDiffDownscaler` |
| `deep4downscaling.core.explainers` | `Explainer`, `ExplainerSongUNetDet`; `postprocess_saliency`, `haversine_distance` (`explainers.saliency_maps`) |
| `deep4downscaling.deep.models.cnn` | `DeepESD` (`cnn.deepesd`), `NoisyDeepESD` (`cnn.noisy_deepesd`), `DeepESDDiscriminator` (`cnn.discriminator`) |
| `deep4downscaling.deep.models.vit` | `DownViT` (`vit.downvit`) |
| `deep4downscaling.deep.models.unet` | `UNet` (`unet.unet`), `SongUNet` (`unet.song_unet`), `ReflectPadder`, `build_padder` |
| `deep4downscaling.deep.models.diffusion` | `EDMPrecond`, `build_edm_model` and the patching utilities |
| `deep4downscaling.deep.loss` | `MseLoss`, `MaeLoss`, `QuantisedMSELoss`, `WeightedMseLoss`, `DWAWeightedMseLoss`, `NLLGaussianLoss`, `NLLBerGammaLoss`, `Asym`, `CRPSLoss`, `CRPSSpectralLoss`, `WeightedDenoisingScoreMatchingLoss`, `BinaryCrossEntropyLoss`, `BernoulliFocalLoss` |
| `deep4downscaling.deep.preprocessing` | `InputNormalizer` |
| `deep4downscaling.deep.utils` | `save_model`, `load_model`, `resume_model`, `EMA` |
| `deep4downscaling.deep.schedulers` | `rampup_expdecay` |
| `deep4downscaling.deep.postprocessors` | `standard`, `from_bergamma_to_pred`, `from_gaussian_to_pred`, `expected_value` |
| `deep4downscaling.utils.diagnostics` | Indices and scores used by the tracker (`Mean`, `P98`, `R01`, `SDII`, `rmse`, `bias`, `relbias`, ...) |
| `deep4downscaling.utils.imputers` | `Imputers` |
| `deep4downscaling.utils.operators` | `log1p`, `cubic`, `sqrt` |
| `deep4downscaling.utils.preprocess` | `build_operator_pipeline`, `read_sample` |
| `deep4downscaling.utils.formatting` | `cordex_ml` |
| `deep4downscaling.utils.zarr` | `open_zarr_store`, `zarr_inspect`, `count_nans`, `read_statistics`, `compute_statistics`, `read_operator_statistics`, `AnemoiZarrStore`, `create_data_array`, `write_array`, `STATISTICS`, `MISSING_UNITS`, `FORMAT_VERSION` |
| `deep4downscaling.utils.log` | `setup_logging` |
| `deep4downscaling.viz` | `plot_date_from_1D_spatial_field`, `plot_date_multivar_from_1D_spatial_field`, `plot_psd`, `plot_psd_spatial`, `plot_psd_temporal` |

Names used as **values in recipes** (`module` and `name` of trainers, downscalers, explainers, pydatasets, models and losses; diagnostic, operator, imputer and formatting names) are part of the recipe format and are changed only with a [migration note](../migration.md).

Internal helpers (names starting with `_`) are not part of the public API and may change without notice.

## Modules

- [cli](cli.md): console commands
- Core
    - [core.datasets](core/datasets.md): NetCDF to Zarr conversion
    - [core.pydatasets](core/pydatasets.md): PyTorch training datasets
    - [core.trainers](core/trainers.md): training
    - [core.downscalers](core/downscalers.md): inference
    - [core.explainers](core/explainers.md): input attribution
- Deep learning
    - [deep.models](deep/models.md): neural networks
    - [deep.loss](deep/loss.md): losses
    - [deep.preprocessing](deep/preprocessing.md): model-side normalization
    - [deep.utils](deep/utils.md): checkpoints, EMA, schedulers, postprocessors
- [utils](utils.md): shared utilities
- [viz](viz.md): visualization

## Docstring style

All public functions and classes use **NumPy-style docstrings** with `Parameters`, `Returns` and optional `Notes` sections, and type hints on every signature. When contributing new code, follow the style in `deep4downscaling.utils.log` and see [Contributing](../contributing.md).
