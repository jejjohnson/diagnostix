---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your machine and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **NumPy ≥ 2.0** | The default namespace; tables built once on the host | NumPy in gives NumPy out; no function needs JAX or xarray installed. |
| **pipekit-array** (`pipekit_array.arrays`) | The namespace, the dtype and the device of a call; masked sums, means and groups; records as pytrees | A change to them is made there. Only functions of the array API standard are called on the namespace; `array_api_strict` in the tests refuses the rest. |
| **gridax** | Grids, masks, derivatives, `area_weights`, and the diagnostics it names | No stencil, metric term or cell area is written here when gridax has it. gridax does not run on `array_api_strict`, so a function that calls it is tested on NumPy and JAX. |
| **geophysix** | Constants and facts at a point | No constant or Earth radius is written here. |
| **functax** (base install, NumPy only) | The wavelet transforms and their cones, the band filter, the EOF basis | No transform, filter or basis is written here. functax takes NumPy and JAX arrays only, so a function that calls it refuses other arrays (`require_functax_namespace`) and is tested with `kinds=FUNCTAX_KINDS`. |
| **JAX** (extra `jax`) | The same functions under `jit`, `vmap` and `grad` | Never imported at module level, and nothing inside the library calls `jax.jit`: the caller jits once, at the top. |
| **xarray** (extra `xarray`) | A DataArray in, a DataArray out, for elementwise functions only | Imported only when a DataArray arrives. |
| **`dataclasses`** | Results that hold several arrays | `frozen=True`, registered as JAX pytrees once JAX loads. |
| **scipy, hypothesis, array-api-strict** (the `test` group) | Reference results and property tests | Never a runtime import. |
| **MetPy, xrft, xskillscore, scikit-learn, functax[jax]** (the `oracles` group) | Reference results | Only the weekly validation tier installs them; an oracle test skips when its package is missing. xrops is never one of them, because it imports diagnostix. |
| **pytest + `--doctest-modules`** | The suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A hand-written Earth radius, g, or a gas constant | `geophysix.earth`, `geophysix.constants.STANDARD` |
| A cell area, a cosine-latitude weight | `gridax.area_weights` |
| A curl, a divergence, a strain, an Okubo–Weiss, a geostrophic velocity, a kinetic energy | the gridax function of that name |
| A density, a potential temperature, a Coriolis parameter, a wind speed | geophysix |
| `xp = np if isinstance(x, np.ndarray) else jnp`, or `x.astype(float)` on an input | `namespace_of`, `floating_inputs` from `pipekit_array.arrays` |
| A constant as an array of the input's dtype, on its device | `pipekit_array.arrays.like` |
| `isinstance(x, xr.DataArray)`, or a call to `xr.apply_ufunc` | `@elementwise` from `pipekit_array.kernels` and `is_dataarray` from `pipekit_array.arrays` |
| `nansum`, `nanmean`, a sum or mean with a mask or weights | `weighted_sum`, `weighted_mean` from `pipekit_array.arrays` |
| `bincount`, `segment_sum`, a `groupby`, an average over rings, days or bins | `Groups` from `pipekit_array.arrays`, built once on the host |
| A ratio that is NaN where its denominator is 0, a host table on an array's device, a mask as an array | `divide_or_nan`, `table_like`, `boolean_like` from `pipekit_array.arrays` |
| A host table or a grid's metric in an array's dtype too | `constants_like` from `pipekit_array.arrays` |
| The checks of another reduction along an axis | `reduction_inputs`, `used_weights` from `pipekit_array.arrays`, `require_axis` from `diagnostix._src.reduce` |
| A frozen result that must be a JAX pytree | `@register_record` from `pipekit_array.arrays` |
| The checks of a call on a grid | `grid_inputs` from `diagnostix._src.grids` |
| Times in a field's precision | `time_offsets` from `diagnostix._src.times` |
| A derivative along an axis of uneven positions | `vertical_derivative` of `_src/columns/derivatives.py`, which calls `gridax.analysis.difference` with the positions |
| A sum or a mean over a centred window | `window_sum` from `diagnostix._src.climate.window` |
| A detrended, tapered field before a transform, \|z\|² | `tapered` from `diagnostix._src.spectra.taper`, `squared_magnitude` from `pipekit_array.arrays` |
| A sum over rings of the wavenumber plane | `Rings` from `diagnostix._src.spectra.rings` |
| The cells of a score, a root with a gradient at 0, a ratio that is ∞ over 0 | `paired_inputs`, `root`, `ratio_or_inf` from `diagnostix._src.skill.moments` |
| The members and cases of an ensemble score | `ensemble_inputs` from `diagnostix._src.skill.members` |
| The face lengths of a grid, a mean onto its faces | `face_lengths`, `face_mean` from `diagnostix._src.budgets.faces` |
| A wavelet transform, a band-pass filter, an EOF basis | `functax.transform`, `functax.filter`, `functax.basis.eigen`; inside, `require_functax_namespace` and `functax_errors` from `diagnostix._src.functax_calls` |
| A new exception for a bad argument | `ValidationError` |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Public functions

These are the decisions of [#15](https://github.com/jejjohnson/diagnostix/issues/15), where the measurements behind them are.

- **Scope.** diagnostix owns a function that takes a field and says something about it, physically or statistically. A quantity gridax already names (curl, divergence, kinetic energy, strain, Okubo–Weiss, geostrophic velocity, shallow-water potential vorticity) stays gridax's, on every grid. A fact at a point (density, θ, wind speed, Coriolis) is geophysix's. Labels, CF and dask are xrops'. Benchmarks are pipekit-evaluate's.
- **Arrays.** One implementation in functions of the Python array API standard, through `pipekit_array.arrays`. JAX and xarray are never imported at module level. Nothing inside the library calls `jax.jit`; the caller jits once, at the top.
- **Dependencies.** NumPy, gridax, geophysix, functax and `pipekit-array[numpy,compat]`. Nothing else from the stack at runtime.
- **Labels.** Elementwise functions carry pipekit's `@elementwise()` and take DataArrays. Functions over a grid or an axis take plain arrays, and xrops wraps them; a DataArray there raises `BackendError`, so labels are never lost silently.
- **Axes.** A field on a grid ends in (y, x), on a collocated gridax grid, with any leading axes. A function along one axis takes `axis=-1`.
- **Missing data.** Boolean, True = use. Functions on a grid take gridax's `mask=`; statistics take `valid=`. A NaN in a valid cell gives NaN. An undefined result is NaN through a double `where`, so that gradients of the other cells stay finite.
- **Weights** are non-negative and need not be normalised.
- **Precision.** The output dtype follows the inputs: float32 stays float32. Nothing enables x64.
- **Units.** SI. Physical constants are geophysix records, passed as keywords with a default; f is an argument, never read from a global.
- **Time.** Float seconds or days for trends and tendencies; integer calendar days and months for climatologies; never `datetime`.
- **Results.** An array, or a frozen dataclass registered as a JAX pytree when JAX is imported.
- **Pure.** Return a new array and never mutate the input.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Args:` (meaning, symbol and unit, no type), `Returns:`, `Raises:` and an executable `Examples:` block.

### 2. Exceptions

- Every error derives from `DiagnostixError`, which is a `ValueError`: `ValidationError` is a bad argument (its shape, a dimension name, its value). The one exception is the array backend, which is shared: pipekit's `BackendError` (a `TypeError` and a `ValueError`) for an array of an unknown library or of several in one call, and a plain `ValueError` for an input that is not real, a mask that is not boolean, an axis that does not hold the samples of a `Groups`, or an unlabelled array next to a DataArray. A new error goes into `exceptions.py`, is exported, and joins the list in `tests/test_exceptions.py`.

### The public API

- Private code lives in `src/diagnostix/_src/<module>/`; the public modules re-export it. Export a public name from its module's `__all__`; both stay in plain `sorted()` order, which `tests/test_public_api.py` checks (ruff's `RUF022` is off: its isort-style order differs). `src/diagnostix/__init__.py` exports `__version__` and the exceptions only.
- A new module declares a sorted `__all__`, joins `SUBMODULES` in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: diagnostix.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public name (``[`DiagnostixError`](xref:api#diagnostix.DiagnostixError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

diagnostix computes through plain functions and frozen `dataclasses` where `python-style` uses `eqx.Module` and einx, because NumPy in must give NumPy out and JAX stays optional. Reductions use the array API's `axis=` and `xp.matmul`. Errors derive from `DiagnostixError`, which is itself a `ValueError`, so `except ValueError` keeps working. Doctests print exact floats only when the value is exactly representable; otherwise they round.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; diagnostix has no CLI. `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
