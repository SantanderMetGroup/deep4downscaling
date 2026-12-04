# Logging

`deep4downscaling` uses the standard-library `logging` module and nothing else, so logs
behave the same in scripts, notebooks, SLURM jobs and distributed runs.

## How it works

- Every library module creates its own logger right after the imports and uses it for all
  messages:

  ```python
  import logging

  logger = logging.getLogger(__name__)
  ```

  Logger names follow the module path (`deep4downscaling.core.trainers.trainer`, ...), so
  all of them are children of the `deep4downscaling` logger.

- The library never configures logging. The package `__init__.py` only adds a
  `logging.NullHandler()` to the `deep4downscaling` logger, so importing the library prints
  nothing until the application configures logging.

- The application configures it once with
  `deep4downscaling.utils.log.setup_logging(level="INFO", log_file=None)`. The console
  commands do this at start-up.

| Level | Used for |
| --- | --- |
| `DEBUG` | Shapes, timings and other details for debugging |
| `INFO` | Milestones: stage started or finished, files written, one line per epoch |
| `WARNING` | Something unexpected that the code recovers from (missing files, default values) |
| `ERROR` | A failure, logged by the command just before exiting |

## `setup_logging`

```python
from deep4downscaling.utils.log import setup_logging

setup_logging(level="INFO", log_file=None)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `level` | `"INFO"` | Minimum level shown: `DEBUG`, `INFO`, `WARNING`, `ERROR` (or an int) |
| `log_file` | none | Also append the records to this file; its folder is created if needed |

It sets the level of the `deep4downscaling` logger, removes the handlers of a previous call
(so calling it again is safe), adds a handler that writes to standard error and, with
`log_file`, a file handler. Records do not propagate to the root logger. The format is:

```
2026-01-31 12:00:00 | INFO     | deep4downscaling.core.trainers.trainer | Starting training for 100 epochs on CUDA
```

`deep4downscaling.utils.log.add_log_file(path)` adds a file handler to an already
configured logger.

## Command line

All commands except `d4d-inspect` call `setup_logging` with the level of the environment
variable `D4D_LOG_LEVEL` (default `INFO`):

```bash
D4D_LOG_LEVEL=DEBUG d4d-train train.yaml
D4D_LOG_LEVEL=WARNING d4d-downscale inference.yaml
```

`d4d-train` also writes the log to `id_dir/outputs/logs/train.log`. The file is appended to,
so a resumed or repeated run continues the same file. `d4d-inspect` prints its report with
`print`, since the report is the result of the command.

## Scripts and notebooks

When the classes are used from Python, nothing is shown until logging is configured:

```python
from deep4downscaling.utils.log import setup_logging
from deep4downscaling.core.trainers.trainer import Trainer

setup_logging("INFO", log_file="path/to/your/project/RUN/outputs/logs/train.log")
```

`D4D_LOG_LEVEL` is only read by the console commands; in a script, pass the level to
`setup_logging`. To silence the library, use `setup_logging("WARNING")` or
`logging.getLogger("deep4downscaling").setLevel(logging.WARNING)`.

## Distributed runs

Under DDP every rank runs the same code, but after the process group starts the
`deep4downscaling` logger of every rank other than 0 is set to `ERROR`
(`deep4downscaling.utils.distributed.silence_non_main_ranks`). Only rank 0 writes `INFO`
messages and `train.log`, so SLURM output shows one line per epoch, not one per GPU.
Errors of any rank are still shown.

## Related

- [Training tracker](tracker.md)
- [Distributed training](distributed.md)
- [Utilities API](../api/utils.md)
