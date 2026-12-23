# Logging

`deep4downscaling` uses the standard-library `logging` module and nothing else, so logs
behave the same in scripts, notebooks, and SLURM jobs.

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

`deep4downscaling.utils.log.start_run_log(id_dir, command, recipe_file)` starts the log
file of one run in `id_dir/outputs/logs/` (see [Command line](#command-line)) and returns its
path.

## Command line

All commands except `d4d-inspect` call `setup_logging` with the level of the environment
variable `D4D_LOG_LEVEL` (default `INFO`):

```bash
D4D_LOG_LEVEL=DEBUG d4d-train train.yaml
D4D_LOG_LEVEL=WARNING d4d-downscale inference.yaml
```

`d4d-train`, `d4d-downscale` and `d4d-explain` also write the log of each run to a new file
in `id_dir/outputs/logs/`, named after the command and the local time at which the run
starts:

```
outputs/logs/
  train_20261222-143005.log
  train_20261223-090112.log      # a resumed or repeated training: a new file
  downscale_20261223-181540.log
  explain_20261224-102233.log
```

An existing file is never added to: if two runs start in the same second, the second one
gets `_2` at the end of its name. The first records of a file say what produced it:

```
2026-12-22 14:30:05 | INFO     | deep4downscaling | d4d train: deep4downscaling 2.0.0
2026-12-22 14:30:05 | INFO     | deep4downscaling | Recipe: /path/to/RUN/train.yaml
2026-12-22 14:30:05 | INFO     | deep4downscaling | Host: gpu-node-01
2026-12-22 14:30:05 | INFO     | deep4downscaling | SLURM job: 123456
2026-12-22 14:30:05 | INFO     | deep4downscaling | Log file: /path/to/RUN/outputs/logs/train_20261222-143005.log
```

The `SLURM job` line is written only when `SLURM_JOB_ID` is set. Records logged before the
run directory is known (a wrong command line or recipe) go to the terminal only. Runs of
earlier versions wrote all trainings to one `train.log`; that file is kept as it is.

`d4d-inspect` prints its report with `print`, since the report is the result of the command.

## Scripts and notebooks

When the classes are used from Python, nothing is shown until logging is configured:

```python
from deep4downscaling.utils.log import setup_logging
from deep4downscaling.core.trainers.trainer import Trainer

setup_logging("INFO", log_file="path/to/your/project/RUN/outputs/logs/my_script.log")
```

`D4D_LOG_LEVEL` is only read by the console commands; in a script, pass the level to
`setup_logging`. To silence the library, use `setup_logging("WARNING")` or
`logging.getLogger("deep4downscaling").setLevel(logging.WARNING)`.

## Related

- [Training tracker](tracker.md)
- [Utilities API](../api/utils.md)
