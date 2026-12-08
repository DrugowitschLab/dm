MATLAB / Octave interface
=========================

**Note:** in version 0.4.0, the interface was updated and tested with [GNU Octave](https://octave.org) (see [GNU Octave](#gnu-octave)). With MATLAB, it is only tested by the automated tests on Linux (see [Testing](#testing)).


Usage
-----

The interface consists of the following MEX functions. The `.m` files of the same names document their use in detail (e.g., `help ddm_fpt`), but the functions need to be compiled before use (see [Compiling](#compiling)).

```Matlab
[g1, g2] = ddm_fpt(mu, bound, delta_t, t_max)
[g1, g2] = ddm_fpt(a, bound, delta_t, t_max, k)
```

computes the first-passage time densities `g1` and `g2` at the upper and lower bound for drift `mu` and symmetric bounds at `-bound` and `bound`, or for weighted accumulation with weights `a` and constant `k` (see [ddm_fpt.m](ddm_fpt.m)).

```Matlab
[g1, g2] = ddm_fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, ...
                        delta_t, t_max[, inv_leak])
```

computes the first-passage time densities for drift `mu`, diffusion variance `sig2`, asymmetric bounds `b_lo` and `b_up` with time derivatives `b_lo_deriv` and `b_up_deriv`, and optional leaky integration with inverse time constant `inv_leak` (see [ddm_fpt_full.m](ddm_fpt_full.m)).

Both density functions accept the additional trailing arguments `'mnorm', 'yes'` to normalise the densities, such that they integrate to 1.

```Matlab
[t, b] = ddm_rand_sym(mu, bound, delta_t, n[, seed])
[t, b] = ddm_rand_asym(mu, b_lo, b_up, delta_t, n[, seed])
[t, b] = ddm_rand_full(mu, sig2, b_lo, b_up, delta_t, n[, inv_leak[, seed]])
```

draw `n` first-passage times `t` and bounds `b` (true for the upper bound) for symmetric bounds, asymmetric bounds, or the general model of `ddm_fpt_full` (see [ddm_rand_sym.m](ddm_rand_sym.m), [ddm_rand_asym.m](ddm_rand_asym.m), and [ddm_rand_full.m](ddm_rand_full.m)). A non-zero `seed` makes the samples reproducible.

See [Quick start](../README.md#quick-start) in the main README for a short example, and [ddm_fpt_example.m](ddm_fpt_example.m) for a more extensive one.

Time-varying parameters, such as drifts and bounds, are given as vectors in steps of `delta_t`, starting at time 0. If they are shorter than required, their last element is repeated, such that scalars specify constant parameters. The only exception is `ddm_fpt_full`, which assumes bound derivatives of 0 beyond the given vectors. All parameters can be of any real numeric type, and must only contain finite values. See [Models and conventions](../README.md#models-and-conventions) in the main README for the underlying diffusion models, and for how to choose `delta_t` for accurate densities and samples.

All functions return two row vectors, but can also be called with fewer outputs. Invalid arguments raise errors with identifiers `<function name>:WrongInput` (invalid argument value), `<function name>:WrongInputs` (wrong number of inputs), or `<function name>:WrongOutputs` (too many outputs). Errors in the computation itself, such as the library running out of memory, raise errors with identifier `<function name>:Failed`.


Compiling
---------

The MEX functions need to be compiled before use, which requires MATLAB R2018a or later and a C++ compiler supported by MATLAB's `mex` (see `mex -setup C++`). To compile them, call

```Matlab
build_mex
```

at the MATLAB prompt in this folder. [build_mex.m](build_mex.m) compiles all MEX functions into this folder, and can also be called from other folders if this folder is on the MATLAB path. Any arguments are passed on to `mex`, such that, for example, `build_mex('-g')` compiles them with debugging information. Alternatively, call

```Shell
matlab -batch build_mex
```

at the shell in this folder (requires MATLAB R2019a or later). Each MEX function can also be compiled individually, e.g., by `mex -R2018a ddm_fpt.cpp ../src/ddm_fpt_lib.cpp`.


Testing
-------

The tests in [tests/](tests/) are run by calling

```Matlab
run_tests
```

at the MATLAB prompt in the [tests/](tests/) folder (or in any folder, if [tests/](tests/) is on the MATLAB path), after compiling the MEX functions. `run_tests` reports the result of each test, and raises an error if any of them fail. The tests are run with both GNU Octave and MATLAB on Linux for every push and pull request, by the GitHub Actions workflow in [../.github/workflows/tests.yml](../.github/workflows/tests.yml).


GNU Octave
----------

The MEX functions can also be compiled, tested, and used with [GNU Octave](https://octave.org), which implements the MATLAB MEX interface. On macOS, Octave can be installed with [Homebrew](https://brew.sh) by `brew install octave` (on Linux, use the distribution's `octave` package; Debian and Ubuntu also require `octave-dev`, called `liboctave-dev` in older releases). Compiling requires an Octave version that supports the `-R2018a` option of `mex`. The functions have been tested with Octave 11.3 on macOS, and the automated tests use the Octave version of the current Ubuntu LTS release.

To compile and test the MEX functions with Octave, call `build_mex` and `run_tests` at the Octave prompt as described above, or call

```Shell
octave --eval "build_mex"
octave --path tests --eval "run_tests"
```

at the shell in this folder. The example script plots its results in figure windows. To run it and keep Octave open to view these figures, use

```Shell
octave --persist --eval "ddm_fpt_example"
```

or call `ddm_fpt_example` at the Octave prompt. Note that passing the tests in Octave does not guarantee that the MEX functions compile and run correctly in MATLAB.
