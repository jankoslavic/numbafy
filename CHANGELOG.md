# Changelog

## 1.0.1 (2026-12-03)

### Fixed
- NumPy scalars (e.g. `np.float64(1.5)`) as constant values: they were written as
  `np.float64(1.5)` in the generated code, which failed to compile.
- Constants that depend on other constants may now be given in any order.
- Minimum SymPy version raised from 1.6 to 1.10 (older versions do not work).

## 1.0.0 (2026-09-20)

First release of the modernised package (the last one on PyPI was 0.52 from 2018).

### Added
- `numbafy_function()`: returns the compiled function directly (no `exec` needed);
  the generated code is kept in its `numbafy_source` attribute.
- The generated code is self-contained: it starts with `import math` and
  `from numba import jit` (switch off with `header=False`).
- `jit_options` (e.g. `{'cache': True}` or `{'fastmath': True}`) are passed to `@jit`.
- `module='numpy'` prints `numpy.sin` etc. instead of `math.sin`, so the compiled
  function also accepts NumPy arrays element-wise.
- A list, tuple or `sympy.Matrix` of expressions gives a function that returns a tuple.
- Parameters and constants may be given by name (strings), and constants may be
  SymPy expressions (also of other constants).
- A free symbol that is neither a parameter nor a constant raises `ValueError`
  instead of producing code that fails at compile time.
- Tests (`pytest`), GitHub Actions for Python 3.10–3.14 and a release workflow
  that publishes to PyPI with trusted publishing.
- `examples/large_model.json.gz`: the ~290 000-operation example expression in
  a version-independent text form.

### Changed
- Expressions are printed with SymPy's `PythonCodePrinter`, so every function is
  fully qualified (`math.sin`, `math.sqrt`, `math.pi`, `abs`, …) and Numba compiles
  it in nopython mode without any imports in the calling namespace. Previously the
  code mixed `math.sin` with bare `sqrt`, `Abs`, `pi`, `exp` that the user had to import.
- Common subexpression elimination is only run when `use_cse=True` (it was
  computed and discarded before).
- Packaging moved from `setup.py` to `pyproject.toml` (hatchling); `numba` is a
  declared dependency; Python 3.10 or newer is required.
- README in Markdown, Showcase notebook rewritten for the new API.

### Removed
- `model.pkl` (a SymPy 1.1 pickle that current SymPy cannot load), `Pipfile`,
  `setup.py`, `readme.rst`.

## 0.52 (2018)

Last release of the original alpha package (`setup.py`, single module).
