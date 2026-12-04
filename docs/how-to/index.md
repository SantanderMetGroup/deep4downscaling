# How-to guides

How-to guides are short, task-oriented pages for solving specific problems. Unlike
[tutorials](../tutorials/index.md), they assume you already know the basics of the library.

## Available guides

| Guide | Task |
| --- | --- |
| [Run the smoke test](smoke-test.md) | Check that a change to the library still runs and gives the same results |
| [Add a model](add-a-model.md) | Add a new architecture and, if needed, its trainer and downscaler |
| [Train on several GPUs](multi-gpu.md) | Move a single-GPU recipe to DDP on one or more nodes |
| [Resume training](resume-training.md) | Continue an interrupted training from a checkpoint |
| [Train an ensemble with the CRPS](ensembles.md) | Train a model with noise as an ensemble with `EnsembleTrainer` |
| [Train a conditional GAN](cgan.md) | Train a model against a discriminator with `CGANTrainer` |

## When to use a how-to vs. a tutorial

- **Tutorial**: you are learning the library and want a guided, end-to-end example.
- **How-to**: you know what you want to achieve and need the steps quickly.
- **User guide**: you want to understand *why* something works the way it does and which
  recipe keys exist.
- **API reference**: you need exact parameter names and return types.
