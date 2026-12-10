# Model-side preprocessing

Preprocessing applied to tensors inside the training and inference loops, on the
same device as the model.

## Contents

- `normalizer.py`: `InputNormalizer`, an `nn.Module` that folds the per-variable
  normalization strategies (`mean_std`, `std`, `max`, `minmax_neg1_1`, `none`) into
  two per-channel buffers and applies them with one in-place `mul_().add_()`,
  then gives the NaNs the value `fill_nan` when the recipe sets it.
  `inverse_transform` undoes the normalization (not the fill) on model predictions. The trainer builds it from
  the normalizer information of the recipe and stores that information in the
  checkpoint metadata; the downscaler rebuilds it from the metadata.
- `__init__.py`: exports `InputNormalizer`.
