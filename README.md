dm
==

[![tests](https://github.com/DrugowitschLab/dm/actions/workflows/tests.yml/badge.svg)](https://github.com/DrugowitschLab/dm/actions/workflows/tests.yml)

A C++11 library that computes first-passage time densities of drift-diffusion models and draws samples from them, with Python and MATLAB / Octave interfaces.

**Note:** this library is about *drift-diffusion models* (DDMs) of decision making, as used in psychology, neuroscience, and economics to model choices and reaction times. It is unrelated to the diffusion models used in generative AI (e.g., for image generation).

*No guarantee is provided for the correctness of the implementation.*

The code is licensed under the New BSD License (see [LICENSE](LICENSE)). If you use it in published work, please cite it (see [Citing](#citing)).


Installation and interfaces
---------------------------

**Python:** install the module `ddm` with

```Shell
pip install git+https://github.com/DrugowitschLab/dm
```

which requires a C++11 compiler. See [python/README.md](python/README.md) for its documentation.

**MATLAB / GNU Octave:** compile the MEX functions by calling `build_mex` in the [matlab/](matlab/) folder, which requires MATLAB R2018a or later (or a recent GNU Octave) and a C++ compiler. See [matlab/README.md](matlab/README.md) for their documentation.

**C++:** the library consists of [src/ddm_fpt_lib.h](src/ddm_fpt_lib.h) and [src/ddm_fpt_lib.cpp](src/ddm_fpt_lib.cpp), and only depends on the C++11 (or later) standard library. To use it, include the header and compile the source file with your code, for example by

```Shell
g++ -std=c++11 -O2 -I dm/src my_code.cpp dm/src/ddm_fpt_lib.cpp -o my_code
```

See [C++ library](#c-library) for its documentation.

All interfaces choose the most efficient library class for the given parameters.

### Differences between the interfaces

The Python and MATLAB / Octave interfaces provide mostly the same functionality, with the following differences:

| | Python | MATLAB / Octave |
|---|---|---|
| Densities | `fpt`, `fpt_w` (weighted), `fpt_full` | `ddm_fpt` (also weighted), `ddm_fpt_full` |
| Sampling | `rand_sym`, `rand_asym` | `ddm_rand_sym`, `ddm_rand_asym`, `ddm_rand_full` |
| Time step and maximum time | `dt`, `tmax` | `delta_t`, `t_max` |
| Normalising densities | `mnorm=True` | `'mnorm', 'yes'` |
| Bound derivatives of `fpt_full` / `ddm_fpt_full` beyond their length | last element repeated | 0 |
| Returned arrays | NumPy arrays | row vectors |

Sampling with time-varying diffusion variance or leaky integration (`ddm_rand_full`) is only available in MATLAB / Octave and C++.


Quick start
-----------

These examples compute the first-passage time densities of a diffusion model with drift 1 and bounds at -1 and 1, and draw samples from it. All of them find a probability of hitting the upper bound of about 0.88, close to the exact value of 1 / (1 + exp(-2)) = 0.8808, and a mean first-passage time of about 0.76 (exact: tanh(1) = 0.7616).

Python:

```Python
import numpy as np
import ddm

# densities in steps of 1 ms until 5 s
dt = 0.001
g1, g2 = ddm.fpt(mu=1.0, bound=1.0, dt=dt, tmax=5.0)
t = dt * np.arange(1, len(g1) + 1)  # times of densities
print("P(upper):", g1.sum() * dt)
print("mean first-passage time:", (t * (g1 + g2)).sum() * dt)

# 10000 samples, drawn exactly, as drift and bounds are constant
t_s, upper = ddm.rand_sym(mu=1.0, bound=1.0, dt=dt, n=10000, seed=1)
print("sampled P(upper):", upper.mean(), "mean time:", t_s.mean())
```

MATLAB / Octave (after compiling the MEX functions, with [matlab/](matlab/) on the path):

```Matlab
% densities in steps of 1 ms until 5 s
delta_t = 0.001;
[g1, g2] = ddm_fpt(1, 1, delta_t, 5);
t = (1:numel(g1)) * delta_t;  % times of densities
fprintf('P(upper): %.4f, mean time: %.4f\n', sum(g1) * delta_t, ...
        sum(t .* (g1 + g2)) * delta_t);

% 10000 samples, drawn exactly, as drift and bounds are constant
[t_s, upper] = ddm_rand_sym(1, 1, delta_t, 10000, 1);
fprintf('sampled P(upper): %.4f, mean time: %.4f\n', mean(upper), mean(t_s));
```

C++:

```C++
#include <iostream>
#include <memory>
#include "ddm_fpt_lib.h"

int main()
{
    // drift 1, bounds at -1 and 1, in steps of 1 ms
    const double dt = 0.001;
    const int n = 5000;  // densities until 5 s
    std::unique_ptr<DMBase> dm(DMBase::create(ExtArray::const_array(1.0),
                                              ExtArray::const_array(1.0), dt));
    ExtArray g1(n), g2(n);
    dm->pdfseq(n, g1, g2);
    double p_upper = 0.0;
    for (int i = 0; i < n; ++i) p_upper += g1[i] * dt;
    std::cout << "P(upper): " << p_upper << std::endl;

    // a single sample
    DMBase::rngeng_t rngeng(1);
    const DMSample s = dm->rand(rngeng);
    std::cout << "sample: t = " << s.t() << ", upper = " << s.upper_bound() << std::endl;
}
```

More extensive examples are [python/ddmmodule_example.py](python/ddmmodule_example.py) and [matlab/ddm_fpt_example.m](matlab/ddm_fpt_example.m).


Models and conventions
----------------------

### Diffusion models

The diffusion models assume a drifting and diffusing particle *x(t)* that starts at *x(0) = 0* and whose time course follows

*dx = mu(t) dt + sig(t) dW* ,

where *mu(t)* is the current drift, *sig(t)* is the current diffusion standard deviation, and *dW* is a Wiener process. Diffusion is terminated as soon as the particle reaches either the upper boundary *theta_u(t)* or lower boundary *theta_l(t)*. The library requires *theta_u(0) > 0* and *theta_l(0) < 0*. The time at which either boundary is reached is the first-passage time. The associated densities, *g_u(t)* and *g_l(t)*, are the joint densities over bounds and first-passage times, such that

*integral_0^infinity (g_u(t) + g_l(t)) dt = 1* .

In addition to perfect integration, the library provides leaky integration

*dx = (- x(t)/tau + mu(t)) dt + sig(t) dW* ,

with constant time constant *tau*, as well as weighted integration

*dx = a(t) (k a(t) dt + dW)* ,

with weights *a(t)*, which may be zero over some times, and a constant *k*.

The library provides specialised classes for time-invariant drifts, *mu(t) = mu_0* for all *t*, time-invariant bounds, *theta(t) = theta_0* for all *t*, symmetric bounds, *theta_l(t) = - theta_u(t)*, and leaks and weights (see [C++ library](#c-library)). Unless otherwise mentioned, a constant unit diffusion variance is assumed, that is *sig^2(t) = 1* for all *t*.

### Conventions

All interfaces share the following conventions:

- Time-varying parameters, such as drifts and bounds, are given in steps of *dt*, starting at time 0, such that their first elements specify the values at time 0, the second elements those at time *dt*, and so on.
- Parameters that are shorter than required are extended by repeating their last element, such that a scalar specifies a constant parameter. The only exception is the MATLAB / Octave function `ddm_fpt_full`, which assumes bound derivatives of 0 beyond the given vectors.
- Parameters must only contain finite values.
- Densities are computed until time *t_max*, at times *dt*, *2 dt*, ..., *n dt*, with *n = max(1, ceil(t_max / dt))*.

### Accuracy

The densities are computed in one of two ways:

- For constant drift and bounds, unit diffusion variance and no leak, they are found by evaluating series expansions at each time. They are accurate irrespective of *dt*, which only determines the times at which they are evaluated.
- Otherwise, they are found by numerically solving an integral equation in steps of *dt*. The accuracy of the resulting densities improves with smaller *dt*, but the computation time grows with the square of the number of steps, *n*. To check whether *dt* is small enough, compare the densities to those for *dt / 2*.

Densities only describe first-passage times until *t_max*. If *dt (sum(g_u) + sum(g_l))* is noticeably smaller than 1, *t_max* is too short, or *dt* too large. The `mnorm` option adds the missing probability mass to the densities' last elements. This normalises the choice probabilities, but does not correct the shape of the first-passage time distribution.

Samples are drawn in one of two ways:

- For constant drift and bounds, unit diffusion variance and no leak, they are drawn exactly by the fast method of Drugowitsch (2016), irrespective of *dt*.
- Otherwise, they are drawn by simulating trajectories with the Euler–Maruyama method in steps of *dt*. As bound crossings are only detected at multiples of *dt*, the trajectories overshoot the bounds, which biases the first-passage times upwards by *O(sqrt(dt))*. This bias approximately corresponds to that of moving the bounds outwards by *0.58 sqrt(sig^2 dt)*, which, for example, is 0.018 for *sig^2 = 1* and *dt = 0.001*. Simulating each sample takes a time proportional to its first-passage time divided by *dt*.


C++ library
-----------

The library consists of [src/ddm_fpt_lib.h](src/ddm_fpt_lib.h) and [src/ddm_fpt_lib.cpp](src/ddm_fpt_lib.cpp) (see [Installation and interfaces](#installation-and-interfaces) for how to compile it, and [Quick start](#quick-start) for an example).

### ExtArray

All diffusion model classes in the library use `ExtArray` to represent vectors of real numbers. It allows the library to use data from other languages without copying it. Its particular feature is that it can be indexed beyond its actual length, in which case it returns a default `last` value. This is particularly useful for diffusion models that have a drift or bounds that vary until a certain time, and then remain constant. Time-invariant (i.e., constant) drifts or bounds are special cases, with a single element, or with size 0 and a given `last` value (see `ExtArray::const_array(x)`).

Internally, `ExtArray` encapsulates a C-style array of type `double[]`, wrapped with a C++11 `std::shared_ptr`. It can operate in two ownership modes:

- Shared ownership: all copies of a particular `ExtArray` share ownership of the encapsulated array through `std::shared_ptr`. As soon as the last instance associated with this array is destroyed, the array itself is deleted. Shared ownership results from calling the constructor with `ExtArray(ExtArray::shared_owner(x), ...)` where `x` is of type `double[]`.

- No ownership: no copy of a particular `ExtArray` owns the array. Here, the array must not be deleted before all `ExtArray` instances that refer to it. The no-ownership state results from calling the constructor with `ExtArray(ExtArray::shared_noowner(x), ...)` where `x` is again of type `double[]`. This mode is particularly useful to avoid copying data when providing interfaces to other languages. Both the MATLAB and the Python interface use this type of ownership extensively.

In addition, `ExtArray(n)` creates a new array of size `n` with shared ownership, for example to hold the densities computed by `pdfseq()`, and `ExtArray::const_array(x)` creates an array of size 0 that returns `x` for all indices, to specify a constant parameter.

If a `last` argument is provided to the constructor of `ExtArray`, this element is returned for indices beyond the size of the stored array. Otherwise, the array's last element at construction is returned. `ExtArray::size()` returns the actual size of the stored array, such that `x[n]` for all `n >= x.size()` returns the same, last element. This last element is not included in `size()`, such that an `ExtArray` of size 0 returns the last element for all indices `n`.


### DMBase and derived classes

All diffusion model classes are based on the abstract `DMBase` class. This class defines the interface to compute first-passage time densities and to draw samples, and provides various factory functions to create diffusion models. For time-varying drifts/bounds, the corresponding vectors need to be specified in steps of *dt*, where *dt* is provided upon construction. Their first elements specify the values at time *t = 0*, and the following ones those at times *dt*, *2 dt*, and so on. The factory functions return a pointer to a new instance, which the caller owns, and which needs to be deleted, for example by wrapping it in a `std::unique_ptr<DMBase>`.

The currently provided factory functions are:

Create a diffusion model with constant or time-varying drift, and constant or time-varying symmetric boundaries:
```C++
DMBase* dm = DMBase::create(const ExtArray& drift, const ExtArray& bound, double dt);
```
In the above, the drift *mu(t)* is specified by `drift`, and the bounds *theta_u(t) = -theta_l(t)* by `bound`. `dt` specifies the time step of the associated vectors.

Create a diffusion model with constant or time-varying drift, constant or time-varying diffusion variance, and constant or time-varying asymmetric boundaries, with or without leaky integration:
```C++
DMBase* dm = DMBase::create(const ExtArray& drift, const ExtArray& sig2,
                            const ExtArray& b_lo, const ExtArray& b_up,
                            const ExtArray& b_lo_deriv, const ExtArray& b_up_deriv,
                            double dt[, double invleak]);
```
In the above, `drift` is the vector of drifts, `sig2` the vector of diffusion variances *sig^2(t)*, `b_lo` the vector specifying the lower boundary *theta_l(t)*, `b_up` the vector specifying the upper boundary *theta_u(t)*, `b_lo_deriv` the vector of time-derivatives of the lower boundary *theta_l'(t)*, and `b_up_deriv` the vector of time-derivatives of the upper boundary *theta_u'(t)*. `dt` again specifies the time step of the associated vectors. The optional `invleak` specifies the inverse leak time constant *1/tau*. If it is not given, or 0, the model does not leak. For compatibility with earlier versions, an infinite `invleak` also results in no leak.

For weighted integration, use:
```C++
DMBase* dm = DMBase::createw(const ExtArray& drift, const ExtArray& bound,
                             double k, double dt);
```
In the above, `drift` specifies the weights *a(t)*, `bound` the symmetric bounds *theta_u(t) = -theta_l(t)*, and `k` the constant *k*.

`DMBase` specifies the following methods to compute the first-passage time densities:

```C++
void pdfseq(int n, ExtArray& g1, ExtArray& g2);
double pdfu(double t);
double pdfl(double t);
```

`pdfseq(n, g1, g2)` computes the first-passage time densities *g_u(t)* and *g_l(t)* in *n* steps of *dt* (provided to the constructor). Both `g1` and `g2` need to have a capacity of at least `n`. After calling `pdfseq(.)`, they contain *g_u(dt), g_u(2 dt), ..., g_u(n dt)* and *g_l(dt), g_l(2 dt), ..., g_l(n dt)*, respectively.

`pdfu(t)` and `pdfl(t)` return *g_u(t)* and *g_l(t)*, respectively. **WARNING**: by default, they call `pdfseq(n,..)` with `n = ceil(t / dt)` and linearly interpolate between the returned values. If the first-passage time densities need to be computed for both boundaries or multiple times, it is always more efficient to call `pdfseq(.)` directly. Only the `DMConstDriftConstBound` and `DMConstDriftConstABound` classes contain specialised implementations of `pdfu(t)` and `pdfl(t)` that are faster than a single call to `pdfseq(.)`.

`DMBase` provides the following method to draw first-passage time and boundary samples:

```C++
DMSample rand(rngeng_t& rngeng);
```
This method returns a single diffusion model sample, where `rngeng` is a C++11 random number generator engine of type `DMBase::rngeng_t` (`std::mt19937`). The returned sample is of type `DMSample`, which provides two methods. The method `t()` returns the first-passage time of the sample, and the method `upper_bound()` returns `true` if the upper boundary was reached, and `false` otherwise.

In addition to the above, `DMBase` provides the following convenience method:

```C++
void DMBase::mnorm(ExtArray& g1, ExtArray& g2) const;
```
This method normalises the mass such that `dt (sum(g1) + sum(g2)) = 1`, and additionally makes sure that `g1(t) >= 0` and `g2(t) >= 0` for all `t`. It does so by adding missing mass to the last elements of `g1` and `g2`, or by scaling `g1` and `g2` if there is excess mass, such that the ratio `sum(g1) / (sum(g1) + sum(g2))` remains unchanged. If `g1` and `g2` contain no positive values, this ratio is undefined, and the missing mass is split equally between the last elements of `g1` and `g2`.


Depending on their arguments, the factory functions create an instance of one of the following classes:

`DMConstDriftConstBound`: constant drift, constant symmetric bounds.

`DMConstDriftConstABound`: constant drift, constant asymmetric bounds.

`DMConstDriftVarBound`: constant drift, time-varying symmetric bounds.

`DMVarDriftVarBound`: time-varying drift, time-varying symmetric bounds.

`DMWVarDriftVarBound`: time-varying drift, time-varying symmetric bounds, weighted integration.

`DMGeneralDeriv`: time-varying drift, time-varying variance, time-varying asymmetric bounds.

`DMGeneralLeakDeriv`: time-varying drift, time-varying variance, time-varying asymmetric bounds, leaky integration.



Testing
-------

The C++ library tests are in [src/test_ddm_fpt_lib.cpp](src/test_ddm_fpt_lib.cpp). To build and run them, call

```Shell
make -C src test
```

The compiler and its flags can be changed by, e.g., `make -C src test CXX=g++ CXXFLAGS="-O2 -std=c++17"`. The tests of the Python module and of the MATLAB / Octave interface are described in [python/README.md](python/README.md) and [matlab/README.md](matlab/README.md).

The GitHub Actions workflow in [.github/workflows/tests.yml](.github/workflows/tests.yml) runs these tests for every push and pull request: the C++ tests on Linux and macOS, the Python tests on Linux, macOS, and Windows, and the MATLAB / Octave tests on Linux, with both GNU Octave and MATLAB.


Citing
------

If you use this library in published work, please cite it, as described in [CITATION.cff](CITATION.cff) (also available through "Cite this repository" on its GitHub page). If you use its fast exact sampling, please also cite

Drugowitsch J (2016). [Fast and accurate Monte Carlo sampling of first-passage times from Wiener diffusion models](https://doi.org/10.1038/srep20490). *Scientific Reports* 6, 20490.

The methods used to compute the densities are described in the references below.


References
----------

In general, the library computes the first-passage time densities by finding the solution to an integral equation, as described in

Smith PL (2000). [Stochastic Dynamic Models of Response Time and Accuracy: A Foundational Primer](https://doi.org/10.1006/jmps.1999.1260). *Journal of Mathematical Psychology*, 44 (3). 408-463.

For constant drift and bounds, it instead uses a much faster method, based on an infinite series expansion of these densities, as described in

Cox DR and Miller HD (1965). *The Theory of Stochastic Processes*. John Wiley & Sons, Inc.

and

Navarro DJ and Fuss IG (2009). [Fast and accurate calculations for first-passage times in Wiener diffusion models](https://doi.org/10.1016/j.jmp.2009.02.003). *Journal of Mathematical Psychology*, 53, 222-230.

In the general case, samples are drawn by simulating trajectories with the Euler–Maruyama method in steps of *dt*. For diffusion models with constant drift, constant (symmetric or asymmetric) boundaries, unit diffusion variance, and without leak, the following significantly faster method based on rejection sampling is used:

Drugowitsch J (2016). [Fast and accurate Monte Carlo sampling of first-passage times from Wiener diffusion models](https://doi.org/10.1038/srep20490). *Scientific Reports* 6, 20490; doi: 10.1038/srep20490.