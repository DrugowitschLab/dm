**Note:** starting with version 1.1.0, the MATLAB interface has only been tested with [GNU Octave](https://octave.org), not with MATLAB itself (see [Testing with GNU Octave](#testing-with-gnu-octave)).

The provided MATLAB MEX functions are

`ddm_fpt`: computed the first-passage time density for symmetric bounds. See [ddm_fpt.m](ddm_fpt.m) for usage information.

`ddm_fpt_full`: computes the first-passage time density for arbitrary bounds. See [ddm_fpt_full.m](ddm_fpt.m) for usage information.

`ddm_rand_sym`: samples first-passage time and boundary from diffusion models with symmetric bounds. See [ddm_rand_sym.m](ddm_rand_sym.m) for usage information.

`ddm_rand_asym`: samples first-passage time and boundary from diffusion models with asymmetric bounds. See [ddm_rand_asym.m](ddm_rand_asym.m) for usage information.

Usage
-----

The MATLAB MEX functions need to be compiled before use, which requires MATLAB R2018a or later. To do so, run

```Shell
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_fpt.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_fpt_full.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_sym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_asym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_full.cpp ../src/ddm_fpt_lib.cpp
```

at the MATLAB prompt. Alternatively, the files can be compiled at the shell. Do do so, use

```Shell
mex -R2018a CXXFLAGS="$CXXFLAGS -std=c++11" ddm_fpt.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS="$CXXFLAGS -std=c++11" ddm_fpt_full.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS="$CXXFLAGS -std=c++11" ddm_rand_sym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS="$CXXFLAGS -std=c++11" ddm_rand_asym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_full.cpp ../src/ddm_fpt_lib.cpp
```

at the Windows Command Prompt (using double quotes, (")), or

```Shell
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_fpt.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_fpt_full.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_sym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_asym.cpp ../src/ddm_fpt_lib.cpp
mex -R2018a CXXFLAGS='$CXXFLAGS -std=c++11' ddm_rand_full.cpp ../src/ddm_fpt_lib.cpp
```

at the Mac and Linux shell command line (using single quotes (')). Note that, for older versions of MATLAB, all occurences of `CXXFLAGS` might need to be replaced with `CFLAGS`.

The location of the `mex` executable and exact syntax for specifying the compiler flags might be depend on OS and installation details.


Testing with GNU Octave
-----------------------

The MEX functions can be compiled and tested without MATLAB, using [GNU Octave](https://octave.org), which implements the MATLAB MEX interface. On macOS, Octave can be installed with [Homebrew](https://brew.sh) by `brew install octave` (on Linux, use the distribution's `octave` package, which on Debian/Ubuntu also requires `liboctave-dev`). Then, compile the MEX functions in this folder at the shell with

```Shell
for f in ddm_fpt ddm_fpt_full ddm_rand_sym ddm_rand_asym ddm_rand_full; do
    CXXFLAGS="-O2 -std=c++11" mkoctfile --mex -R2018a $f.cpp ../src/ddm_fpt_lib.cpp || break
done
```

which creates the files `ddm_*.mex`. The example script plots its results in figure windows. To run it and keep Octave open to view these figures, use

```Shell
octave --persist --eval "ddm_fpt_example"
```

or call `ddm_fpt_example` at the Octave prompt.

Alternatively, the MEX functions can be compiled at the Octave prompt with `mex ddm_fpt.cpp ../src/ddm_fpt_lib.cpp`, and so on. Note that Octave is not MATLAB: passing these tests does not guarantee that the MEX functions compile and run correctly in MATLAB.
