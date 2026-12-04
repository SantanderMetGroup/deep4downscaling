# create_datasets

Recipe template to convert raw NetCDF files into an AI-ready Zarr store with `d4d-create`.

| File | Purpose |
| --- | --- |
| `template.yaml` | Input files, variables, time range and frequency, NaN imputation and output path |

Write one recipe per store (for example one for the predictors and one for the predictands),
then run:

```bash
d4d-create template.yaml
d4d-inspect path/to/your/output.zarr   # check variables, period, shape and statistics
```

The available imputers are in `deep4downscaling.utils.imputers` (`Imputers`). Values and units
are copied without conversion: convert the source files first if you need other units.
