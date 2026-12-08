dm
==

[![tests](https://github.com/DrugowitschLab/dm/actions/workflows/tests.yml/badge.svg)](https://github.com/DrugowitschLab/dm/actions/workflows/tests.yml)

A C++11 library that computes first-passage time densities of drift-diffusion models and draws samples from them, with Python and MATLAB / Octave interfaces.

**Note:** this library is about *drift-diffusion models* (DDMs) of decision making, as used in psychology, neuroscience, and economics to model choices and reaction times. It is unrelated to the diffusion models used in generative AI (e.g., for image generation).

*No guarantee is provided for the correctness of the implementation.*

The code is licensed under the New BSD License (see [LICENSE](LICENSE)).

Content
-------

The library provides classes and methods, written in C++11, that on one hand compute the first-passage time densities of diffusion models with two absorbing boundaries, and on the other hand draw first-passage time and boundary samples. Each specialised class is derived from the abstract class `DMBase`, and is optimised to compute these densities and draw samples for a particular type of diffusion model. The library supports leaky/weighted integration, time-varying drift rates, and time-varying symmetric or asymmetric boundaries.

In addition to the C++11 library, Python and MATLAB / Octave interfaces are provided. Both choose the most efficient library class for the given parameters.

The diffusion models assume a drifting and diffusing particle *x(t)* that starts at *x(0) = 0* and whose time course follows

*dx = mu(t) dt + sig(t) dW* ,

where *mu(t)* is the current drift, *sig(t)* is the current diffusion standard deviation, and *dW* is a Wiener process. Diffusion is terminated as soon as the particle reaches either the upper boundary *theta_u(t)* or lower boundary *theta_l(t)*. The library requires *theta_u(0) > 0* and *theta_l(0) < 0*. The time at which either boundary is reached is the first-passage time. The associated densities, *g_u(t)* and *g_l(t)*, are the joint densities over bounds and first-passage times, such that

*integral_0^infinity (g_u(t) + g_l(t)) dt = 1* .

In addition to perfect integration, the library provides leaky integration

*dx = (- x(t)/tau + mu(t)) dt + sig(t) dW* ,

with constant time constant *tau*, as well as weighted integration

*dx = a(t) (k a(t) dt + dW)* ,

with weights *a(t)*, which may be zero over some times, and a constant *k*.

The library provides specialised classes for time-invariant drifts, *mu(t) = mu_0* for all *t*, time-invariant bounds, *theta(t) = theta_0* for all *t*, symmetric bounds, *theta_l(t) = - theta_u(t)*, and leaks and weights (see below). Unless otherwise mentioned, a constant unit diffusion variance is assumed, that is *sig^2(t) = 1* for all *t*.

Usage
-----

The library headers and source are in [src/](src/). They require a C++ compiler that supports the C++11 (or later) standard.

### ExtArray

All diffusion model classes in the library use `ExtArray` to represent vectors of real numbers. It allows the library to use data from other languages without copying it. Its particular feature is that it can be indexed beyond its actual length, in which case it returns a default `last` value. This is particularly useful for diffusion models that have a drift or bounds that vary until a certain time, and then remain constant. Time-invariant (i.e., constant) drifts or bounds are special cases, with a single element, or with size 0 and a given `last` value (see `ExtArray::const_array(x)`).

Internally, `ExtArray` encapsulates a C-style array of type `double[]`, wrapped with a C++11 `std::shared_ptr`. It can operate in two ownership modes:

- Shared ownership: all copies of a particular `ExtArray` share ownership of the encapsulated array through `std::shared_ptr`. As soon as the last instance associated with this array is destroyed, the array itself is deleted. Shared ownership results from calling the constructor with `ExtArray(ExtArray::shared_owner(x), ...)` where `x` is of type `double[]`.

- No ownership: no copy of a particular `ExtArray` owns the array. Here, the array must not be deleted before all `ExtArray` instances that refer to it. The no-ownership state results from calling the constructor with `ExtArray(ExtArray::shared_noowner(x), ...)` where `x` is again of type `double[]`. This mode is particularly useful to avoid copying data when providing interfaces to other languages. Both the MATLAB and the Python interface use this type of ownership extensively.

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


Interfaces
----------

See [matlab/README.md](matlab/README.md) and [python/README.md](python/README.md) for a description of the corresponding interface. The Python module can be installed by `pip install git+https://github.com/DrugowitschLab/dm`.


Testing
-------

The C++ library tests are in [src/test_ddm_fpt_lib.cpp](src/test_ddm_fpt_lib.cpp). To build and run them, call

```Shell
make -C src test
```

The compiler and its flags can be changed by, e.g., `make -C src test CXX=g++ CXXFLAGS="-O2 -std=c++17"`. The tests of the Python module and of the MATLAB / Octave interface are described in [python/README.md](python/README.md) and [matlab/README.md](matlab/README.md).

The GitHub Actions workflow in [.github/workflows/tests.yml](.github/workflows/tests.yml) runs these tests for every push and pull request: the C++ tests on Linux and macOS, the Python tests on Linux, macOS, and Windows, and the MATLAB / Octave tests on Linux, with both GNU Octave and MATLAB.


References
----------

In general, the library computes the first-passage time densities by finding the solution to an integral equation, as described in

Smith PL (2000). [Stochastic Dynamic Models of Response Time and Accuracy: A Foundational Primer](https://doi.org/10.1006/jmps.1999.1260). *Journal of Mathematical Psychology*, 44 (3). 408-463.

For constant drift and bounds, it instead uses a much faster method, based on an infinite series expansion of these densities, as described in

Cox DR and Miller HD (1965). *The Theory of Stochastic Processes*. John Wiley & Sons, Inc.

and

Navarro DJ and Fuss IG (2009). [Fast and accurate calculations for first-passage times in Wiener diffusion models](https://doi.org/10.1016/j.jmp.2009.02.003). *Journal of Mathematical Psychology*, 53, 222-230.

In the general case, samples are drawn by simulating trajectories with the Euler–Maruyama method in steps of *dt*. As the simulated trajectories overshoot the bounds, the sampled first-passage times are biased upwards by *O(sqrt(dt))*. For diffusion models with constant drift, constant (symmetric or asymmetric) boundaries, unit diffusion variance, and without leak, the following significantly faster method based on rejection sampling is used:

Drugowitsch J (2016). [Fast and accurate Monte Carlo sampling of first-passage times from Wiener diffusion models](https://doi.org/10.1038/srep20490). *Scientific Reports* 6, 20490; doi: 10.1038/srep20490.