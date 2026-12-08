**Note:** starting with version 1.1.0, the MATLAB interface has only been tested with [GNU Octave](https://octave.org), not with MATLAB itself (see [Testing with GNU Octave](#testing-with-gnu-octave)).

The provided MATLAB MEX functions are

`ddm_fpt`: computed the first-passage time density for symmetric bounds. See [ddm_fpt.m](ddm_fpt.m) for usage information.

`ddm_fpt_full`: computes the first-passage time density for arbitrary bounds. See [ddm_fpt_full.m](ddm_fpt.m) for usage information.

`ddm_rand_sym`: samples first-passage time and boundary from diffusion models with symmetric bounds. See [ddm_rand_sym.m](ddm_rand_sym.m) for usage information.

`ddm_rand_asym`: samples first-passage time and boundary from diffusion models with asymmetric bounds. See [ddm_rand_asym.m](ddm_rand_asym.m) for usage information.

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

at the MATLAB prompt in the [tests/](tests/) folder, after compiling the MEX functions. `run_tests` raises an error if any of the tests fail.


GNU Octave
----------

The MEX functions can also be compiled, tested, and used with [GNU Octave](https://octave.org), which implements the MATLAB MEX interface. On macOS, Octave can be installed with [Homebrew](https://brew.sh) by `brew install octave` (on Linux, use the distribution's `octave` package, which on Debian/Ubuntu also requires `liboctave-dev`). Then, call `build_mex` and `run_tests` at the Octave prompt as described above, or call

```Shell
octave --eval "build_mex"
octave --path tests --eval "run_tests"
```

at the shell in this folder. The example script plots its results in figure windows. To run it and keep Octave open to view these figures, use

```Shell
octave --persist --eval "ddm_fpt_example"
```

or call `ddm_fpt_example` at the Octave prompt. Note that Octave is not MATLAB: passing the tests in Octave does not guarantee that the MEX functions compile and run correctly in MATLAB.
