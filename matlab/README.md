MATLAB / Octave interface
=========================

**Note:** starting with version 1.1.0, the interface is tested with [GNU Octave](https://octave.org) (see [GNU Octave](#gnu-octave)), and with MATLAB only by the automated tests on Linux (see [Testing](#testing)). It has not otherwise been used with MATLAB since then.

The interface consists of the following MEX functions:

`ddm_fpt`: computes the first-passage time densities for symmetric bounds, optionally with weighted accumulation. See [ddm_fpt.m](ddm_fpt.m) for usage information.

`ddm_fpt_full`: computes the first-passage time densities for asymmetric bounds and time-varying diffusion variance, optionally with leaky integration. See [ddm_fpt_full.m](ddm_fpt_full.m) for usage information.

`ddm_rand_sym`: samples first-passage times and bounds from diffusion models with symmetric bounds. See [ddm_rand_sym.m](ddm_rand_sym.m) for usage information.

`ddm_rand_asym`: samples first-passage times and bounds from diffusion models with asymmetric bounds. See [ddm_rand_asym.m](ddm_rand_asym.m) for usage information.

`ddm_rand_full`: samples first-passage times and bounds from diffusion models with asymmetric bounds and time-varying diffusion variance, optionally with leaky integration. See [ddm_rand_full.m](ddm_rand_full.m) for usage information.

The `.m` files only document the functions, which need to be compiled before use (see below). Time-varying parameters, such as drifts and bounds, are given as vectors in steps of `delta_t`, starting at time 0. If they are shorter than required, their last element is repeated, such that scalars specify constant parameters. The only exceptions are the bound derivatives of `ddm_fpt_full`, which are assumed to be 0 beyond the given vectors. All parameters can be of any real numeric type, and must only contain finite values. All functions return two row vectors, but can also be called with fewer outputs. Invalid arguments raise errors with identifiers `<function name>:WrongInput`, `<function name>:WrongInputs` (wrong number of inputs), or `<function name>:WrongOutputs` (too many outputs). Errors in the computation itself, such as the library running out of memory, raise errors with identifier `<function name>:Failed`.

See [ddm_fpt_example.m](ddm_fpt_example.m) for an example that uses these functions.


Compiling
---------

The MEX functions need to be compiled before use, which requires MATLAB R2018a or later, and a C++ compiler that is supported by MATLAB's `mex` (see `mex -setup C++`). To compile them, call

```Matlab
build_mex
```

at the MATLAB prompt, in this folder. This compiles all MEX functions with [build_mex.m](build_mex.m), which can also be called from other folders if this folder is on the MATLAB path. Any arguments are passed on to `mex`, such that, for example, `build_mex('-g')` compiles them with debugging information. Alternatively, call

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

at the MATLAB prompt in the [tests/](tests/) folder (or in any folder, if [tests/](tests/) is on the MATLAB path), after compiling the MEX functions. `run_tests` raises an error if any of the tests fail. The tests are run with both GNU Octave and MATLAB on Linux for every push and pull request, by the GitHub Actions workflow in [../.github/workflows/tests.yml](../.github/workflows/tests.yml).


GNU Octave
----------

The MEX functions can also be compiled, tested, and used with [GNU Octave](https://octave.org), which implements the MATLAB MEX interface. On macOS, Octave can be installed with [Homebrew](https://brew.sh) by `brew install octave` (on Linux, use the distribution's `octave` package, which on Debian/Ubuntu also requires `octave-dev`, called `liboctave-dev` in older releases). Compiling requires an Octave version that supports the `-R2018a` option of `mex`. The functions have been tested with Octave 11.3 on macOS, and are tested with the Octave version of the current Ubuntu LTS release by the automated tests.

To compile and test the MEX functions with Octave, call `build_mex` and `run_tests` at the Octave prompt as described above, or call

```Shell
octave --eval "build_mex"
octave --path tests --eval "run_tests"
```

at the shell in this folder. The example script plots its results in figure windows. To run it and keep Octave open to view these figures, use

```Shell
octave --persist --eval "ddm_fpt_example"
```

or call `ddm_fpt_example` at the Octave prompt. Note that Octave is not MATLAB: passing the tests in Octave does not guarantee that the MEX functions compile and run correctly in MATLAB.
