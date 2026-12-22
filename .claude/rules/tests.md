---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `--doctest-modules` on `src/diagnostix` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `DiagnostixError`, which is a `ValueError`; `BackendError` is pipekit's |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `tests/conftest.py` | `jax_enable_x64` is on whenever JAX is importable; tests marked `jax` or `xarray` are skipped when it is not |
| `tests/test_import_isolation.py` | Importing every module loads neither JAX nor xarray, and no stack library but gridax, geophysix, functax, pipekit-array and pipekit-ops |
| `tests/test_harness.py` | The checks of `pipekit_array.testing` pass on toy functions, each closed form and library in `tests/_oracles.py` agrees with an independent evaluation, and every stored xrops value is what its name says |
| CI job "without JAX and xarray" | The base install imports and passes the tests with neither installed |
| The validation tier (weekly, the `oracles` lane) | The `oracles` group resolves, and the comparisons with it pass |
| `uv sync --locked` in every test job | `uv.lock` matches the pins in `pyproject.toml` |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/diagnostix` in the unit tier on CI and in `uv run poe test-cov` |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`, `jax`, `xarray`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/diagnostix` and `scripts` |

Each function brings five tests, as `add-diagnostic` lays out, with the helpers of `tests/`:

1. **Closed form** or stored reference, at a stated tolerance, in float64 (`assert_matches_oracle`, `tests/_oracles.py`). A closed form comes first, and `xrops_values` only where xrops is right ([#16](https://github.com/jejjohnson/diagnostix/issues/16)).
2. **Backends**: NumPy, JAX, `array_api_strict` and dask give the same values. A function that calls gridax runs on NumPy and JAX only (`assert_backends_agree`, with `kinds=GRID_KINDS`), and one that dask cannot run says so in its docstring (`kinds=EAGER_KINDS`; `labelled=True` for an elementwise function, `assert_refuses_dataarrays` for the others).
3. **Transforms**: under JAX, eager, `jit` and `vmap` over a batch of one agree (`assert_traces`).
4. **Gradients**: autodiff against central differences where the function is smooth, and finite on the valid cells when others are invalid (`assert_grad_matches_fd`, `assert_finite_gradient`).
5. **Precision**: float32 in gives float32 out (`assert_backends_agree` checks it).

A test on random draws uses `assert_mean` of `pipekit_array.testing`. xrops will import diagnostix, so its values are stored in `tests/data/`, with the geotoolz commit in each file name, by `write_xrops.py`, which refuses another commit; add an array there rather than a test dependency, and check it against its formula in `tests/test_harness.py`.

### Test tiers

The markers are registered in `pyproject.toml` (`strict_markers = true`):

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or an external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The "Environments" workflow (`environments.yml`) runs the unit tests again without JAX and xarray, and the comparisons with the `oracles` group are the validation tier, which runs weekly. `jax` and `xarray` are not tiers: they say what a test needs.

### Tests that assert on random draws

diagnostix draws no random numbers; its tests do, for ensembles and property tests. A failing `hypothesis` example is pinned with an explicit `@example` so it keeps being run.

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
