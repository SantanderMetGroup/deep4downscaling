# Add a model

This guide adds a new architecture to `deep4downscaling` and, when its forward signature or
training objective differs from the default, the trainer and downscaler that go with it.

## 1. Write the model

Put the model in the family folder of `deep4downscaling/deep/models/` (`cnn/`, `unet/`,
`diffusion/`), in a module named after it in lower case, for example
`deep4downscaling/deep/models/cnn/mycnn.py`. Reuse the blocks of
`deep4downscaling/deep/models/blocks.py` (for example `build_output_activations` and
`apply_output_activations` for per-variable output activations).

Follow the PyTorch style of the library (CONTRIBUTING, section 9):

- one named attribute per layer in `__init__`, in the order of use, with keyword arguments;
- constructor arguments stored as attributes, shapes validated with a clear `ValueError`;
- an explicit `forward`, one operation per line, stages labelled with short comments and a
  shape comment on every non-obvious reshape;
- the paper cited in the class docstring (NumPy style);
- no hard-coded devices.

```python
import torch
from torch import nn


class MyCNN(nn.Module):
    """
    Two-layer CNN for statistical downscaling.

    Parameters
    ----------
    x_shape : Sequence[int]
        Shape of the predictors without the batch dimension, (C, H, W).

    y_shape : Sequence[int]
        Shape of the predictands without the batch dimension, (C, H, W).

    filters : int, optional
        Filters of the convolutions. By default 32.
    """

    def __init__(self, x_shape, y_shape, filters: int = 32) -> None:
        super().__init__()
        if len(x_shape) != 3:
            raise ValueError("x_shape must be (C, H, W)")
        self.x_shape = x_shape
        self.y_shape = y_shape
        self.filters = filters

        self.conv_1 = nn.Conv2d(in_channels=x_shape[0], out_channels=filters, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(in_channels=filters, out_channels=filters, kernel_size=3, padding=1)
        self.out = nn.Linear(in_features=filters * x_shape[1] * x_shape[2],
                             out_features=y_shape[0] * y_shape[1] * y_shape[2])

    def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        B = x.shape[0]

        x = self.conv_1(x)
        x = torch.relu(x)

        x = self.conv_2(x)
        x = torch.relu(x)

        x = torch.flatten(x, start_dim=1)
        x = self.out(x)

        # (B, V * H * W) -> (B, V, GP): the output of every model is flat
        return x.view(B, self.y_shape[0], -1)
```

Accept `forward(x, f)` (and ignore `f` if the model has no forcing input): the base
`Trainer`, `Downscaler` and `Explainer` call `model(x, f)`, so such a model needs no other
class.

## 2. Select it from a recipe

Recipes import the class by `module` and `name` and pass `kwargs` to the constructor; there
is no registry to update.

```yaml
model_info:
  model_params:
    name: MyCNN
    module: deep4downscaling.deep.models.cnn.mycnn
    kwargs:
      x_shape: [15, 16, 16]
      y_shape: [1, 128, 128]
      filters: 32
```

Always write `kwargs`: inference rebuilds the model from `model_params.kwargs` stored in
the checkpoint (`deep4downscaling.deep.utils.load_model`). The module path is part of every
checkpoint, so do not rename a module once checkpoints exist without mapping the old path.

## 3. Add a trainer and downscaler, if needed

A model-specific trainer is needed when the model is not called as `model(x, f)` with the
loss `loss_function(target=y, output=prediction)`: another signature (SongUNet:
`model(x, t, cond_low, cond_high)`), a training objective (diffusion noise, ensembles) or
extra loss arguments. Subclass the base classes in new modules
`deep4downscaling/core/trainers/trainer_<model>.py` and
`deep4downscaling/core/downscalers/downscaler_<model>.py`.

### Trainer (`deep4downscaling.core.trainers.trainer.Trainer`)

| Method | Override when | Contract |
| --- | --- | --- |
| `model_backprop(model, data, optimizer, loss_function, device, is_this_training=True, **kwargs)` | Always, in a custom trainer | Prepare the batch (`self._prepare_batch` or `self._prepare_batch_with_cond_high`: device and normalization), `optimizer.zero_grad`, forward inside `self._amp_ctx()`, loss, `self._backward(loss)` when training; return the detached loss. The optimizer step is done by the loop. `**kwargs` receives `training_params.kwargs` |
| `predict_batch(model, data, device)` | When `model_backprop` is overridden and training-time metrics should work | Return `(prediction, target)` in normalized space, without backpropagation. For a distributional head, return the expected value (the base class uses `deep4downscaling.deep.postprocessors.expected_value`) |
| `get_pydatasets()` | When the dataset needs extra arguments (see `ResDiffTrainer`) | Return `(train_dataset, valid_dataset)` and call `self.cont_metadata(train_dataset)` |
| `__init__` | To read model-specific recipe keys | Call `super().__init__(...)` first; add anything inference needs to `self.metadata_dict` |

```python
from deep4downscaling.core.trainers.trainer import Trainer


class MyModelTrainer(Trainer):
    def model_backprop(self, model, data, optimizer, loss_function, device,
                       is_this_training=True, **kwargs):
        x, y, f = self._prepare_batch(data, device)
        optimizer.zero_grad(set_to_none=True)
        with self._amp_ctx():
            prediction = model(x)
            loss = loss_function(target=y, output=prediction)
        if is_this_training:
            self._backward(loss)
        return loss.detach()

    def predict_batch(self, model, data, device):
        x, y, f = self._prepare_batch(data, device)
        with self._amp_ctx():
            prediction = model(x)
        return prediction, y
```

### Downscaler (`deep4downscaling.core.downscalers.downscaler.Downscaler`)

| Method | Override when | Contract |
| --- | --- | --- |
| `_predict_batch(batch_dates, model)` | Deterministic model with another call signature | Build the inputs (`self._prepare_predictors(batch_dates)`, `self._prepare_forcings(batch_dates)`), run the model inside `torch.inference_mode()` and `self._amp_ctx()`, return the output in normalized space on the device |
| `_predict_block(dates, model, batch_size, verbose)` | Stochastic models (one sampling chain per member) | Return a `(M, T, C, G)` array in physical space; use `self._iter_date_batches`, `self._denormalize_prediction` and `self._prediction_to_numpy` |

If the model has a forward signature that the base `Explainer` cannot call, subclass
`Explainer` and override `_attribution_forward` (see `ExplainerSongUNetDet`). For the
training tracker, point `tracker.func_module` / `tracker.func_name` to the new downscaler.

Recipes select the classes like the model:

```yaml
d4d_trainer:                 # train.yaml
  name: MyModelTrainer
  module: deep4downscaling.core.trainers.trainer_mymodel

d4d_downscaler:              # inference.yaml
  name: MyModelDownscaler
  module: deep4downscaling.core.downscalers.downscaler_mymodel
```

## 4. Recipes, documentation and tests

1. Add `recipes/<MODEL>/` with one training recipe per loss (`train_<loss>.yaml`, or
   `train.yaml` for a single one) and one `inference.yaml`. `run_ID` and `model_save_name`
   are the same UPPERCASE name. List them in `recipes/README.md`.
2. Add the model to the folder README, to [Models](../user-guide/models.md) (table and a
   subsection with its main arguments and reference) and to the
   [models API page](../api/deep/models.md).
3. Add a small configuration to the smoke test (`recipes/<model>/` and `tier2_models.txt`)
   and run it, see [Run the smoke test](smoke-test.md).

## Related

- [Models](../user-guide/models.md)
- [Losses](../user-guide/losses.md)
- [Trainers API](../api/core/trainers.md)
- [Downscalers API](../api/core/downscalers.md)
- [Contributing](../contributing.md)
