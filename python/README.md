Python interface
================

The Python module `ddm` provides first-passage time densities and samples of drift-diffusion models, using the C++ library in [../src](../src).

Installation
------------

The module requires Python 3.9 or later, and NumPy 1.22 or later. It can be built and installed directly from GitHub with

```Shell
pip install git+https://github.com/DrugowitschLab/dm
```

or from a local copy of the repository with

```Shell
pip install .
```

in the repository's root directory. Building requires a C++11 compiler. All other build requirements (NumPy, CMake, and the [scikit-build-core](https://scikit-build-core.readthedocs.io) build backend) are installed automatically. The package is configured in [pyproject.toml](../pyproject.toml), and its build in [CMakeLists.txt](CMakeLists.txt).

The module supports free-threaded Python builds (3.13t and later, tested with 3.14t) without re-enabling the global interpreter lock (GIL).

Note that this module is unrelated to [PyDDM](https://github.com/mwshinn/PyDDM), which some of its versions also import as `ddm`.

Usage
-----

The module provides the following functions, which are also documented in their docstrings (e.g., `help(ddm.fpt)`). All arguments can be given by position or by keyword. For a short example, see [Quick start](../README.md#quick-start) in the main README.

Time-varying parameters, such as drifts and bounds, are given in steps of `dt`, starting at time 0. They can be scalars or 1D array-likes, such as NumPy arrays, lists, or tuples, of real numbers (of any type that NumPy can convert to `float64`). If they are shorter than required, their last element is repeated. Thus, a scalar or single-element array specifies a constant parameter. Parameters must not be empty, and must only contain finite values (no NaN or infinity). See [Models and conventions](../README.md#models-and-conventions) in the main README for the underlying diffusion models, and for how to choose `dt` for accurate densities and samples.

```Python
(g1, g2) = ddm.fpt(mu, bound, dt, tmax, mnorm=False)
```

computes the first-passage time densities of a diffusion model with drift `mu` and bounds at `-bound` and `bound`, with `bound[0] > 0`. The densities are computed in steps of `dt` until time `tmax`, and returned as NumPy arrays `g1` and `g2` for the upper and lower bound, respectively, for times `dt, 2 dt, ..., n dt`, with `n = max(1, ceil(tmax / dt))`.

If `mnorm` is true, negative densities (which can result from numerical errors) are set to 0, and the densities are normalised such that their sum times `dt` is 1. Missing mass, e.g., for first-passage times beyond `tmax`, is added to their last elements, and excess mass is removed by scaling them, such that the ratio between the probabilities of hitting either bound remains unchanged. If the densities are all zero, this ratio is undefined, and the mass is split equally between both bounds.

```Python
(g1, g2) = ddm.fpt_w(a, k, bound, dt, tmax, mnorm=False)
```

computes the first-passage time densities of weighted accumulation, `dx = a(t) (k a(t) dt + dW)`, with weights `a`, which can be 0 at some or all times, and with the finite scalar `k` that scales the drift. `bound`, `dt`, `tmax` and `mnorm` are as for `fpt()`.

```Python
(g1, g2) = ddm.fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt, tmax,
                        inv_leak=0.0, mnorm=False)
```

computes the first-passage time densities for drift `mu`, diffusion variance `sig2` (positive), lower and upper bounds `b_lo` and `b_up` (with `b_lo[0] < 0 < b_up[0]`), and their time derivatives `b_lo_deriv` and `b_up_deriv`. As for all parameters, the last elements of `b_lo_deriv` and `b_up_deriv` are repeated if they are shorter than required (whereas the MATLAB interface assumes zero derivatives beyond their length). The finite and non-negative `inv_leak` is the inverse time constant of leaky integration, `dx = (mu(t) - inv_leak x) dt + sqrt(sig2(t)) dW`, where `inv_leak = 0` (the default) results in no leak. `dt`, `tmax` and `mnorm` are as for `fpt()`.

```Python
(t, b) = ddm.rand_sym(mu, bound, dt, n, seed=0)
```

draws `n` first-passage time and bound samples from a diffusion model with drift `mu` and bounds at `-bound` and `bound`, with `bound[0] > 0`. If `mu` and `bound` are constant (i.e., scalars or of size 1), fast exact sampling is used. Otherwise, trajectories are simulated by the Euler–Maruyama method in steps of `dt`. As bound crossings are only detected at multiples of `dt`, the trajectories overshoot the bounds, which biases the first-passage times upwards by O(sqrt(`dt`)).

The integer `seed` sets the random number generator seed, such that samples are reproducible for the same seed. If it is 0, the random number generator is seeded from the system's random source.

The returned `t` and `b` are NumPy arrays of size `n` and of type float and bool, respectively. `t` contains the sampled first-passage times, and `b` is true if the upper bound was reached.

```Python
(t, b) = ddm.rand_asym(mu, b_lo, b_up, dt, n, seed=0)
```

performs the same sampling as `rand_sym()`, but for asymmetric bounds `b_lo` and `b_up`, with `b_lo[0] < 0 < b_up[0]`. If `mu`, `b_lo` and `b_up` are all constant, fast exact sampling is used.

See [ddmmodule_example.py](ddmmodule_example.py) for an example that compares the results of these functions with analytical values.

### Errors and threads

Invalid arguments raise a `TypeError` or `ValueError`, or an `OverflowError` for integers that are too large, such as `n` or `seed` of 2**31 or larger. If the computation itself fails, a `MemoryError` or `RuntimeError` is raised. All functions release the GIL while computing, such that they can run concurrently in multiple threads.

Testing
-------

The tests in [tests/](tests/) use [pytest](https://pytest.org). To run them, install the module with its test dependencies, and call `pytest` in the repository root:

```Shell
pip install .[test]
pytest
```
