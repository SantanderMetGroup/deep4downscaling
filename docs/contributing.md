# Contributing

Thank you for contributing to `deep4downscaling`!

## Branching model

| Branch | Purpose |
| --- | --- |
| `main` | Stable, release-ready code |
| `devel` | Active development and integration |
| `feature/<name>` | One branch per change, created from `devel` |

All pull requests must target **`devel`**. Never commit directly to `main` or `devel`. Maintainers periodically merge `devel` into `main` and create tagged releases.

## For collaborators (with write access)

```bash
git clone https://github.com/SantanderMetGroup/deep4downscaling.git
cd deep4downscaling
git checkout devel
git pull origin devel
git checkout -b feature/my-change
# ... make changes ...
git push -u origin feature/my-change
```

Open a PR with base branch `devel`.

## For external contributors

1. Fork the repository on GitHub
2. Clone your fork and add upstream:

   ```bash
   git clone https://github.com/<your-username>/deep4downscaling.git
   cd deep4downscaling
   git remote add upstream https://github.com/SantanderMetGroup/deep4downscaling.git
   git fetch upstream
   git checkout -b feature/my-change upstream/devel
   ```

3. Push to your fork and open a PR against `SantanderMetGroup/deep4downscaling`, base branch `devel`

## Code rules

The full rules are in the contribution guidelines shared with `deep4downscaling`. In short:

| Topic | Rule |
| --- | --- |
| Folders | Every new folder has a `README.md` |
| Script headers | First line `# SPDX-License-Identifier: MIT`, then a module docstring with a short description and the author |
| Docstrings | Every function and class, [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html): short description, `Parameters`, `Returns`, optional `Notes` |
| Type hints | On every parameter and return value |
| Public API | Names without a leading `_` in the modules of the [API reference](api/index.md) are stable; internal helpers start with `_`. Renames or signature changes are stated in the PR and added to the [migration guide](migration.md) |
| Logging | Standard `logging` with `logger = logging.getLogger(__name__)`; no `print` in library code; logging is configured only by the entry points (`deep4downscaling.utils.log.setup_logging`, level from `D4D_LOG_LEVEL`). See [Logging](user-guide/logging.md) |
| Training monitoring | Only the file-based tracker (`tracker` block, `deep4downscaling.utils.tracker`); no MLflow or other services, no credentials in recipes. See [Training tracker](user-guide/tracker.md) |
| Errors | Raise exceptions (`ValueError`, `TypeError`, ...) for runtime checks, never `assert`; no mutable default arguments |
| Paths | No absolute or personal paths in code, recipes or docs; use placeholders such as `path/to/your/data.zarr` |
| Data | Never commit data (`.nc`, `.zarr`), checkpoints (`.pt`) or outputs |
| Refactors | Changes that should not alter results are checked by running the same recipes with fixed seeds before and after, and comparing the outputs |
| PyTorch modules | Named layers in `__init__`, explicit `forward`, shapes commented on reshapes; keep layer order and attribute names so existing checkpoints still load |

## Documentation contributions

When adding or changing public API:

1. Write a **NumPy-style docstring**: the API reference is generated from it
2. For a new module, add a page (or a `:::` directive) under `docs/api/`, mirroring the package layout
3. Update the relevant **user guide** page if the change affects recipes, workflows or conventions
4. Add a **how-to** page for a new end-to-end capability
5. Add every new page to `nav` in `mkdocs.yml`
6. Build the docs locally:

   ```bash
   pip install -e ".[docs]"
   mkdocs serve    # live preview at http://127.0.0.1:8000
   mkdocs build    # must finish without errors
   ```

### Documentation checklist for PRs

- [ ] Docstrings added or updated for new public functions and classes
- [ ] API reference page added or updated, and it renders correctly
- [ ] Public API table in `docs/api/index.md` updated if needed
- [ ] User guide updated if behaviour, recipe keys or conventions changed
- [ ] Recipes in `recipes/` updated if recipe keys or values changed
- [ ] Migration guide updated for renamed or removed public names
- [ ] New pages added to `nav` in `mkdocs.yml`
- [ ] `mkdocs build` finishes without errors

## Questions

Open a [GitHub issue](https://github.com/SantanderMetGroup/deep4downscaling/issues) for questions, bug reports or documentation improvements.
