"""Tests of the Python interface of the diffusion model library.

Run with "pytest" in the repository root, after installing the module with
"pip install .[test]". These tests focus on the interface: argument handling,
error checking, and that results are consistent across functions and with
analytical values. The numerical accuracy of the underlying library is tested
in more detail by its C++ tests in src/.
"""

import importlib.metadata
import inspect
import pathlib
import subprocess
import sys
import sysconfig
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import ddm


# Euler-Maruyama overshoot correction: the first-passage times of simulated
# trajectories correspond to bounds shifted outwards by EM_BETA sqrt(sig2 dt)
# (Broadie, Glasserman & Kou, 1997), with EM_BETA = -zeta(1/2) / sqrt(2 pi)
EM_BETA = 0.5825971579390106

# number of standard errors that sample statistics may deviate from their
# expected values; statistical tests use fixed seeds, but the sampled values
# depend on the standard library's implementation of random distributions
N_SE = 5


def arr(*x):
    return np.array(x, dtype=float)


def p_up_asym(mu, b_lo, b_up):
    """Probability of hitting the upper bound, for constant drift and bounds."""
    if mu == 0:
        return -b_lo / (b_up - b_lo)
    return np.expm1(-2 * mu * b_lo) / (np.exp(-2 * mu * b_lo) - np.exp(-2 * mu * b_up))


def mean_t_asym(mu, b_lo, b_up):
    """Mean first-passage time, for constant drift and bounds."""
    if mu == 0:
        return -b_lo * b_up
    p_up = p_up_asym(mu, b_lo, b_up)
    return (p_up * b_up + (1 - p_up) * b_lo) / mu


def mean_t_sym(mu, bound):
    return mean_t_asym(mu, -bound, bound)


def pdf_stats(g1, g2, dt):
    """Returns total mass, P(upper bound), and mean first-passage time."""
    t = dt * np.arange(1, len(g1) + 1)
    mass = (g1.sum() + g2.sum()) * dt
    return mass, g1.sum() * dt / mass, (t * (g1 + g2)).sum() * dt / mass


def lib_deriv(x, dt):
    """Finite-difference derivative of x in steps of dt, as the library computes
    it for time-varying bounds (central differences, forward difference at 0)."""
    d = np.empty(len(x) + 1)
    d[0] = (x[1] - x[0]) / dt
    d[1:-2] = (x[2:] - x[:-2]) / (2 * dt)
    d[-2] = (x[-1] - x[-2]) / (2 * dt)
    d[-1] = 0.0
    return d


def check_samples(t, b, p_up_exp, t_mean_exp):
    """Checks P(upper bound) and mean first-passage time of samples."""
    n = len(t)
    assert abs(b.mean() - p_up_exp) < N_SE * np.sqrt(p_up_exp * (1 - p_up_exp) / n)
    assert abs(t.mean() - t_mean_exp) < N_SE * t.std() / np.sqrt(n)


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------

FUNCTION_PARAMS = {
    "fpt": ["mu", "bound", "dt", "tmax", "mnorm"],
    "fpt_w": ["a", "k", "bound", "dt", "tmax", "mnorm"],
    "fpt_full": ["mu", "sig2", "b_lo", "b_up", "b_lo_deriv", "b_up_deriv",
                 "dt", "tmax", "inv_leak", "mnorm"],
    "rand_sym": ["mu", "bound", "dt", "n", "seed"],
    "rand_asym": ["mu", "b_lo", "b_up", "dt", "n", "seed"],
}


def test_version():
    assert ddm.__version__ == importlib.metadata.version("ddm")


def test_module_docstring():
    assert "drift-diffusion" in ddm.__doc__
    for name in FUNCTION_PARAMS:
        assert name in ddm.__doc__


@pytest.mark.parametrize("name", FUNCTION_PARAMS)
def test_signature_and_docstring(name):
    f = getattr(ddm, name)
    assert list(inspect.signature(f).parameters) == FUNCTION_PARAMS[name]
    assert f.__doc__.strip()
    assert "(" not in f.__doc__.splitlines()[0]   # signature not in docstring


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"),
                    reason="requires free-threaded Python")
def test_free_threading_gil_stays_disabled():
    assert not sys._is_gil_enabled()


# ---------------------------------------------------------------------------
# fpt
# ---------------------------------------------------------------------------

def test_fpt_output():
    g1, g2 = ddm.fpt(arr(0.8), arr(1.1), 0.3, 1.0)
    for g in (g1, g2):
        assert isinstance(g, np.ndarray)
        assert g.dtype == np.float64 and g.shape == (4,)   # ceil(1.0 / 0.3)
        assert np.all(g >= 0)


@pytest.mark.parametrize("mu", [0.0, 0.8, -1.2, 2.5])
def test_fpt_analytical(mu):
    bound, dt = 1.1, 0.0005
    g1, g2 = ddm.fpt(arr(mu), arr(bound), dt, 15.0)
    mass, p_up, t_mean = pdf_stats(g1, g2, dt)
    assert mass == pytest.approx(1, abs=1e-6)
    assert p_up == pytest.approx(p_up_asym(mu, -bound, bound), abs=1e-6)
    assert t_mean == pytest.approx(mean_t_sym(mu, bound), abs=1e-4)


def test_fpt_mnorm():
    dt = 0.01
    g1, g2 = ddm.fpt(arr(0.5), arr(1.5), dt, 1.0)
    h1, h2 = ddm.fpt(arr(0.5), arr(1.5), dt, 1.0, True)
    assert (h1.sum() + h2.sum()) * dt == pytest.approx(1, abs=1e-12)
    assert h1.sum() / (h1.sum() + h2.sum()) == pytest.approx(g1.sum() / (g1.sum() + g2.sum()))
    # only the last elements change
    np.testing.assert_array_equal(h1[:-1], g1[:-1])
    np.testing.assert_array_equal(h2[:-1], g2[:-1])
    h1f, h2f = ddm.fpt(arr(0.5), arr(1.5), dt, 1.0, mnorm=False)
    np.testing.assert_array_equal(h1f, g1)


def test_fpt_keywords():
    g = ddm.fpt(arr(0.5), arr(1.5), 0.01, 1.0)
    h = ddm.fpt(mu=arr(0.5), bound=arr(1.5), dt=0.01, tmax=1.0)
    np.testing.assert_array_equal(g, h)


def test_fpt_vector_drift():
    # constant drift as vector uses the time-varying drift implementation
    g1, g2 = ddm.fpt(arr(0.8), arr(1.1), 0.005, 2.0)
    h1, h2 = ddm.fpt(arr(0.8, 0.8, 0.8), arr(1.1), 0.005, 2.0)
    np.testing.assert_allclose(h1, g1, atol=1e-7)
    np.testing.assert_allclose(h2, g2, atol=1e-7)


@pytest.mark.parametrize("mu", [arr(0.5), 0.5 + 0.3 * np.sin(np.arange(400) * 0.005)])
def test_fpt_varying_bound_vs_fpt_full(mu):
    # constant / time-varying drift with collapsing bound
    dt = 0.005
    bound = 0.6 + 0.7 * np.exp(-np.arange(400) * dt)
    deriv = lib_deriv(bound, dt)
    g1, g2 = ddm.fpt(mu, bound, dt, 3.0)
    h1, h2 = ddm.fpt_full(mu, arr(1.0), -bound, bound, -deriv, deriv, dt, 3.0)
    np.testing.assert_allclose(g1, h1, atol=1e-6)
    np.testing.assert_allclose(g2, h2, atol=1e-6)
    assert pdf_stats(g1, g2, dt)[0] == pytest.approx(1, abs=dt)


@pytest.mark.parametrize("dt, tmax", [(0.0, 1.0), (-0.1, 1.0), (np.nan, 1.0),
                                      (0.1, 0.0), (0.1, -1.0), (0.1, np.nan),
                                      (0.1, np.inf), (1e-9, 10.0), (np.inf, 1.0)])
def test_fpt_invalid_dt_tmax(dt, tmax):
    with pytest.raises(ValueError):
        ddm.fpt(arr(0.5), arr(1.0), dt, tmax)


def test_fpt_mnorm_without_mass():
    # densities underflow to 0, such that mnorm splits the mass equally
    g1, g2 = ddm.fpt(0.5, 1.0, 1e-4, 1e-4, mnorm=True)
    np.testing.assert_allclose([g1[0] * 1e-4, g2[0] * 1e-4], [0.5, 0.5], rtol=1e-12)


@pytest.mark.parametrize("mnorm", [False, True])
def test_fpt_tmax_below_dt_gives_one_step(mnorm):
    # tmax / dt underflows to 0, but densities are still returned for one step
    for g in (ddm.fpt(arr(0.5), arr(1.0), 1e308, 1e-300, mnorm),
              ddm.fpt_w(arr(1.0), 0.5, arr(1.0), 1e308, 1e-300, mnorm),
              ddm.fpt_full(*full_args(), 1e308, 1e-300, 0.0, mnorm)):
        assert g[0].shape == g[1].shape == (1,)


@pytest.mark.parametrize("x, msg", [(np.ones((2, 2)), "scalar or 1D"),
                                    (np.array([]), "empty"), ([], "empty")])
def test_fpt_invalid_array_shape(x, msg):
    with pytest.raises(ValueError, match="mu.*" + msg):
        ddm.fpt(x, arr(1.0), 0.01, 1.0)
    with pytest.raises(ValueError, match="bound.*" + msg):
        ddm.fpt(arr(0.5), x, 0.01, 1.0)


@pytest.mark.parametrize("x", [np.array([1j]), ["a"], np.array([np.datetime64(1, "s")])])
def test_fpt_invalid_array_type(x):
    with pytest.raises((TypeError, ValueError)):
        ddm.fpt(x, arr(1.0), 0.01, 1.0)


@pytest.mark.parametrize("x", [np.nan, [0.5, np.nan], [None], np.inf, [0.5, -np.inf]])
def test_fpt_not_finite(x):
    with pytest.raises(ValueError, match="mu must be finite"):
        ddm.fpt(x, arr(1.0), 0.01, 1.0)
    with pytest.raises(ValueError, match="bound must be finite"):
        ddm.fpt(arr(0.5), [1.0] + list(np.atleast_1d(x)), 0.01, 1.0)


@pytest.mark.parametrize("x", [np.nan, np.inf])
def test_rand_not_finite(x):
    # would otherwise not terminate, as no bound is reached
    with pytest.raises(ValueError, match="bound must be finite"):
        ddm.rand_sym(arr(0.5), arr(x), 0.01, 3, 1)
    with pytest.raises(ValueError, match="mu must be finite"):
        ddm.rand_sym(arr(x), arr(1.0), 0.01, 3, 1)
    with pytest.raises(ValueError, match="b_up must be finite"):
        ddm.rand_asym(arr(0.5, 0.5), arr(-1.0), arr(x), 0.01, 3, 1)
    with pytest.raises(ValueError, match="dt"):
        ddm.rand_sym(arr(0.5, 0.5), arr(1.0), x, 3, 1)


@pytest.mark.parametrize("bound", [0.0, -1.0, [0.0, 1.0], [-0.5, 1.0]])
def test_fpt_invalid_bound(bound):
    with pytest.raises(ValueError, match=r"bound\[0\]"):
        ddm.fpt(arr(0.5), bound, 0.01, 1.0)


def test_fpt_mnorm_bool_error():
    class NoBool:
        def __bool__(self):
            raise RuntimeError("no truth value")
    with pytest.raises(RuntimeError, match="no truth value"):
        ddm.fpt(arr(0.5), arr(1.0), 0.01, 1.0, NoBool())


@pytest.mark.parametrize("mu, bound", [
    (0.5, 1.5),                       # Python scalars
    ([0.5], [1.5]),                   # lists
    (np.float32(0.5), [1.5]),         # NumPy scalar, other float type
    (np.array([1, 1]), np.array([2])),                      # integer arrays
    (np.array([0.5, 0.7], dtype=">f8"), [1.5, 1.4, 1.3]),   # non-native byte order
    ((0.5, 0.7), np.array([1.5, 1.4, 1.3], dtype=np.float32)),
])
def test_fpt_array_likes(mu, bound):
    g = ddm.fpt(mu, bound, 0.01, 1.0)
    h = ddm.fpt(np.atleast_1d(np.asarray(mu, dtype=float)),
                np.atleast_1d(np.asarray(bound, dtype=float)), 0.01, 1.0)
    np.testing.assert_array_equal(g[0], h[0])
    np.testing.assert_array_equal(g[1], h[1])


def test_fpt_strided_arrays():
    dt = 0.01
    bound = 0.6 + 0.7 * np.exp(-np.arange(100) * dt)
    mu = 0.5 + 0.3 * np.sin(np.arange(100) * dt)
    g1, g2 = ddm.fpt(mu, bound, dt, 2.0)
    h1, h2 = ddm.fpt(np.repeat(mu, 2)[::2], np.repeat(bound, 2)[::2], dt, 2.0)
    np.testing.assert_array_equal(g1, h1)
    np.testing.assert_array_equal(g2, h2)


# ---------------------------------------------------------------------------
# fpt_w
# ---------------------------------------------------------------------------

def test_fpt_w_constant_weight_is_fpt():
    # dx = a (k a dt + dW) with a = 1 is dx = k dt + dW
    g = ddm.fpt_w(arr(1.0), 0.8, arr(1.1), 0.005, 2.0)
    h = ddm.fpt(arr(0.8), arr(1.1), 0.005, 2.0)
    np.testing.assert_allclose(g, h, atol=1e-6)


def test_fpt_w_vs_fpt_full():
    # dx = a (k a dt + dW) has drift k a^2 and variance a^2
    dt, k = 0.005, 0.7
    a = 0.8 + 0.5 * np.cos(3 * np.arange(400) * dt)
    g1, g2 = ddm.fpt_w(a, k, arr(1.1), dt, 3.0)
    h1, h2 = ddm.fpt_full(k * a**2, a**2, arr(-1.1), arr(1.1), arr(0.0), arr(0.0), dt, 3.0)
    np.testing.assert_allclose(g1, h1, atol=1e-6)
    np.testing.assert_allclose(g2, h2, atol=1e-6)


def test_fpt_w_mnorm_and_keywords():
    dt = 0.01
    g1, g2 = ddm.fpt_w(a=arr(1.0), k=0.5, bound=arr(1.5), dt=dt, tmax=1.0, mnorm=True)
    assert (g1.sum() + g2.sum()) * dt == pytest.approx(1, abs=1e-12)


def test_fpt_w_errors():
    with pytest.raises(ValueError):
        ddm.fpt_w(arr(1.0), 0.5, arr(1.0), 0.0, 1.0)
    with pytest.raises(ValueError):
        ddm.fpt_w(arr(1.0), 0.5, arr(1.0), 0.1, 0.0)
    with pytest.raises(ValueError):
        ddm.fpt_w(np.ones((2, 2)), 0.5, arr(1.0), 0.1, 1.0)
    with pytest.raises(TypeError):
        ddm.fpt_w(arr(1.0), "k", arr(1.0), 0.1, 1.0)
    with pytest.raises(ValueError, match=r"bound\[0\]"):
        ddm.fpt_w(arr(1.0), 0.5, arr(0.0), 0.1, 1.0)
    with pytest.raises(ValueError, match="a must not be empty"):
        ddm.fpt_w([], 0.5, arr(1.0), 0.1, 1.0)
    for k in (np.nan, np.inf):
        with pytest.raises(ValueError, match="k needs to be finite"):
            ddm.fpt_w(arr(1.0), k, arr(1.0), 0.1, 1.0)


def test_fpt_w_zero_weights():
    dt = 0.005
    # leading zero weights delay the densities, as x(t) = 0 until then
    g1, g2 = ddm.fpt_w([0.0] * 100 + [0.8], 0.7, 1.1, dt, 4.0)
    h1, h2 = ddm.fpt_w(0.8, 0.7, 1.1, dt, 4.0)
    assert np.all(g1[:100] == 0) and np.all(g2[:100] == 0)
    np.testing.assert_allclose(g1[100:], h1[:-100], atol=1e-12)
    np.testing.assert_allclose(g2[100:], h2[:-100], atol=1e-12)
    # zero weights in between match tiny weights, and densities are 0 while
    # weights are 0 and the bound is constant
    t = np.arange(800) * dt
    zero = ((t >= 0.5) & (t < 1.0)) | ((t >= 2.0) & (t < 2.5))
    a = np.where(zero, 0.0, 0.8 + 0.3 * np.cos(3 * t))
    for bound in (arr(1.1), 0.6 + 0.7 * np.exp(-t)):
        g = ddm.fpt_w(a, 0.7, bound, dt, 4.0)
        h = ddm.fpt_w(np.where(zero, 1e-6, a), 0.7, bound, dt, 4.0)
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, h, atol=1e-8)
    g1, g2 = ddm.fpt_w(a, 0.7, 1.1, dt, 4.0)
    assert np.all(g1[zero] == 0) and np.all(g2[zero] == 0)
    # all-zero weights never reach the bound
    g1, g2 = ddm.fpt_w(0.0, 0.7, 1.1, dt, 1.0)
    assert np.all(g1 == 0) and np.all(g2 == 0)


def test_fpt_w_array_likes():
    g = ddm.fpt_w([1.0, 0.8], 0.5, 1.2, 0.01, 1.0)
    h = ddm.fpt_w(arr(1.0, 0.8), 0.5, arr(1.2), 0.01, 1.0)
    np.testing.assert_array_equal(g, h)


# ---------------------------------------------------------------------------
# fpt_full
# ---------------------------------------------------------------------------

def full_args(mu=0.8, sig2=1.0, b_lo=-1.1, b_up=1.1):
    return arr(mu), arr(sig2), arr(b_lo), arr(b_up), arr(0.0), arr(0.0)


def test_fpt_full_symmetric_is_fpt():
    g = ddm.fpt_full(*full_args(), 0.005, 2.0)
    h = ddm.fpt(arr(0.8), arr(1.1), 0.005, 2.0)
    np.testing.assert_allclose(g, h, atol=1e-7)


@pytest.mark.parametrize("mu, b_lo, b_up", [(0.8, -0.7, 1.2), (-1.5, -1.0, 0.6)])
def test_fpt_full_asymmetric_analytical(mu, b_lo, b_up):
    dt = 0.0005
    g1, g2 = ddm.fpt_full(*full_args(mu, 1.0, b_lo, b_up), dt, 15.0)
    mass, p_up, t_mean = pdf_stats(g1, g2, dt)
    assert mass == pytest.approx(1, abs=1e-6)
    assert p_up == pytest.approx(p_up_asym(mu, b_lo, b_up), abs=1e-6)
    assert t_mean == pytest.approx(mean_t_asym(mu, b_lo, b_up), abs=1e-4)


def test_fpt_full_variance_rescaling():
    # variance sig^2 is unit variance with drift and bounds divided by sig
    sig = 1.5
    g = ddm.fpt_full(*full_args(0.8, sig**2, -1.2, 1.2), 0.005, 2.0)
    h = ddm.fpt(arr(0.8 / sig), arr(1.2 / sig), 0.005, 2.0)
    np.testing.assert_allclose(g, h, atol=1e-6)


def test_fpt_full_leak():
    args = full_args(0.8, 1.0, -0.9, 1.2)
    g = ddm.fpt_full(*args, 0.005, 2.0)
    np.testing.assert_array_equal(ddm.fpt_full(*args, 0.005, 2.0, 0.0), g)
    np.testing.assert_allclose(ddm.fpt_full(*args, 0.005, 2.0, 1e-9), g, atol=1e-6)
    g1, g2 = ddm.fpt_full(*args, 0.005, 2.0, inv_leak=1.0)
    assert np.max(np.abs(g1 - g[0])) > 0.01
    # leak slows down integration, such that the bounds are reached later
    assert pdf_stats(g1, g2, 0.005)[2] > pdf_stats(*g, 0.005)[2]


def test_fpt_full_mnorm_and_keywords():
    dt = 0.01
    mu, sig2, b_lo, b_up, d_lo, d_up = full_args()
    g1, g2 = ddm.fpt_full(mu=mu, sig2=sig2, b_lo=b_lo, b_up=b_up, b_lo_deriv=d_lo,
                          b_up_deriv=d_up, dt=dt, tmax=1.0, mnorm=True)
    assert (g1.sum() + g2.sum()) * dt == pytest.approx(1, abs=1e-12)
    h1, h2 = ddm.fpt_full(mu, sig2, b_lo, b_up, d_lo, d_up, dt, 1.0, 0.0, True)
    np.testing.assert_array_equal(g1, h1)


def test_fpt_full_errors():
    with pytest.raises(ValueError):
        ddm.fpt_full(*full_args(), 0.0, 1.0)
    with pytest.raises(ValueError):
        ddm.fpt_full(*full_args(), 0.1, 0.0)
    with pytest.raises(ValueError):
        ddm.fpt_full(*full_args(), 0.1, 1.0, -0.5)
    args = list(full_args())
    for i in range(6):
        bad = args.copy()
        bad[i] = np.ones((2, 2))
        with pytest.raises(ValueError):
            ddm.fpt_full(*bad, 0.1, 1.0)
    with pytest.raises(TypeError):
        ddm.fpt_full(*args[:5], 0.1, 1.0)


@pytest.mark.parametrize("b_lo, b_up, msg", [(0.0, 1.0, "b_lo"), (0.5, 1.0, "b_lo"),
                                             (-1.0, 0.0, "b_up"), (-1.0, -0.5, "b_up")])
def test_fpt_full_invalid_bounds(b_lo, b_up, msg):
    with pytest.raises(ValueError, match=msg + r"\[0\]"):
        ddm.fpt_full(*full_args(0.8, 1.0, b_lo, b_up), 0.01, 1.0)


@pytest.mark.parametrize("sig2", [0.0, -1.0, [1.0, 0.0], [1.0, -np.inf]])
def test_fpt_full_invalid_sig2(sig2):
    mu, _, b_lo, b_up, d_lo, d_up = full_args()
    with pytest.raises(ValueError, match="sig2"):
        ddm.fpt_full(mu, sig2, b_lo, b_up, d_lo, d_up, 0.01, 1.0)


@pytest.mark.parametrize("inv_leak", [-0.5, np.nan, np.inf])
def test_fpt_full_invalid_leak(inv_leak):
    with pytest.raises(ValueError, match="inv_leak"):
        ddm.fpt_full(*full_args(), 0.01, 1.0, inv_leak)


def test_fpt_full_array_likes():
    g = ddm.fpt_full(0.8, 1, -1.1, [1.1, 1.0], 0, [-10.0, -5.0, 0.0], 0.01, 1.0)
    h = ddm.fpt_full(arr(0.8), arr(1.0), arr(-1.1), arr(1.1, 1.0), arr(0.0),
                     arr(-10.0, -5.0, 0.0), 0.01, 1.0)
    np.testing.assert_array_equal(g, h)


# ---------------------------------------------------------------------------
# rand_sym / rand_asym
# ---------------------------------------------------------------------------

def test_rand_sym_output_and_seed():
    t, b = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100, 1234)
    assert t.dtype == np.float64 and t.shape == (100,) and np.all(t > 0)
    assert b.dtype == np.bool_ and b.shape == (100,)
    t2, b2 = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100, 1234)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(b, b2)
    t3, _ = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100, 4321)
    assert not np.array_equal(t, t3)
    # seed 0 (default) seeds from system random source
    t4, _ = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100)
    t5, _ = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100, 0)
    assert not np.array_equal(t4, t5)


@pytest.mark.parametrize("mu, bound", [(0.8, 1.1), (-1.5, 1.0), (0.0, 0.9)])
def test_rand_sym_fast_statistics(mu, bound):
    t, b = ddm.rand_sym(arr(mu), arr(bound), 0.001, 100000, 1234)
    check_samples(t, b, p_up_asym(mu, -bound, bound), mean_t_sym(mu, bound))


def test_rand_sym_simulated_statistics():
    # drift vector uses Euler-Maruyama simulation in steps of dt
    mu, bound, dt = 0.8, 1.1, 0.001
    t, b = ddm.rand_sym(arr(mu, mu), arr(bound), dt, 20000, 1234)
    assert np.allclose(t / dt, np.round(t / dt))   # on time grid
    bound_em = bound + EM_BETA * np.sqrt(dt)
    check_samples(t, b, p_up_asym(mu, -bound_em, bound_em), mean_t_sym(mu, bound_em))


def test_rand_sym_errors():
    with pytest.raises(ValueError):
        ddm.rand_sym(arr(0.8), arr(1.1), 0.0, 10)
    with pytest.raises(ValueError):
        ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 0)
    with pytest.raises(ValueError):
        ddm.rand_sym(np.ones((2, 2)), arr(1.1), 0.001, 10)
    with pytest.raises(TypeError):
        ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 10.5)
    with pytest.raises(ValueError, match=r"bound\[0\]"):
        ddm.rand_sym(arr(0.8), arr(0.0), 0.001, 10)


def test_rand_sym_keywords_and_array_likes():
    t, b = ddm.rand_sym(arr(0.8), arr(1.1), 0.001, 100, 1234)
    t2, b2 = ddm.rand_sym(mu=0.8, bound=[1.1], dt=0.001, n=100, seed=1234)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(b, b2)
    # negative seeds are valid seeds
    t3, _ = ddm.rand_sym(0.8, 1.1, 0.001, 100, seed=-5)
    t4, _ = ddm.rand_sym(0.8, 1.1, 0.001, 100, seed=-5)
    np.testing.assert_array_equal(t3, t4)


def test_rand_asym_output_and_seed():
    t, b = ddm.rand_asym(arr(0.8), arr(-0.7), arr(1.2), 0.001, 100, 1234)
    assert t.dtype == np.float64 and t.shape == (100,) and np.all(t > 0)
    assert b.dtype == np.bool_ and b.shape == (100,)
    t2, b2 = ddm.rand_asym(arr(0.8), arr(-0.7), arr(1.2), 0.001, 100, 1234)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(b, b2)


@pytest.mark.parametrize("mu, b_lo, b_up", [(0.8, -0.7, 1.2), (-2.0, -0.6, 1.0)])
def test_rand_asym_fast_statistics(mu, b_lo, b_up):
    t, b = ddm.rand_asym(arr(mu), arr(b_lo), arr(b_up), 0.001, 100000, 1234)
    check_samples(t, b, p_up_asym(mu, b_lo, b_up), mean_t_asym(mu, b_lo, b_up))


def test_rand_asym_simulated_statistics():
    mu, b_lo, b_up, dt = 0.8, -0.7, 1.2, 0.001
    t, b = ddm.rand_asym(arr(mu, mu), arr(b_lo), arr(b_up), dt, 20000, 1234)
    em = EM_BETA * np.sqrt(dt)
    check_samples(t, b, p_up_asym(mu, b_lo - em, b_up + em), mean_t_asym(mu, b_lo - em, b_up + em))


@pytest.mark.parametrize("b_lo, b_up", [(0.0, 1.0), (0.5, 1.0), (-1.0, 0.0), (-1.0, -0.5)])
def test_rand_asym_invalid_bounds(b_lo, b_up):
    with pytest.raises(ValueError):
        ddm.rand_asym(arr(0.8), arr(b_lo), arr(b_up), 0.001, 10)


def test_rand_asym_errors():
    with pytest.raises(ValueError):
        ddm.rand_asym(arr(0.8), arr(-1.0), arr(1.0), 0.0, 10)
    with pytest.raises(ValueError):
        ddm.rand_asym(arr(0.8), arr(-1.0), arr(1.0), 0.001, -1)
    with pytest.raises(ValueError):
        ddm.rand_asym(arr(0.8), np.array([]), arr(1.0), 0.001, 10)
    with pytest.raises(TypeError):
        ddm.rand_asym(arr(0.8), arr(-1.0), arr(1.0), 0.001)


def test_rand_asym_keywords_and_array_likes():
    t, b = ddm.rand_asym(arr(0.8, 0.9), arr(-0.7), arr(1.2), 0.001, 100, 1234)
    t2, b2 = ddm.rand_asym(mu=[0.8, 0.9], b_lo=-0.7, b_up=(1.2,), dt=0.001, n=100, seed=1234)
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(b, b2)


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

def test_concurrent_calls_match_serial_calls():
    dt = 0.005
    bounds = [0.6 + 0.1 * i + 0.7 * np.exp(-np.arange(200) * dt) for i in range(8)]

    def fpt(bound):
        return ddm.fpt(arr(0.5), bound, dt, 2.0)

    def rand(seed):
        return ddm.rand_sym(arr(0.5, 0.6), arr(1.0), 0.001, 2000, seed)

    serial_fpt = [fpt(b) for b in bounds]
    serial_rand = [rand(s) for s in range(1, 9)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent_fpt = list(pool.map(fpt, bounds))
        concurrent_rand = list(pool.map(rand, range(1, 9)))
    for s, c in zip(serial_fpt + serial_rand, concurrent_fpt + concurrent_rand):
        np.testing.assert_array_equal(s[0], c[0])
        np.testing.assert_array_equal(s[1], c[1])


def test_gil_released_during_computation():
    # while a long computation runs in another thread, this thread can run
    # Python code without long interruptions only if the computation released
    # the GIL; otherwise, this thread stalls for the whole computation
    dt = 0.0005
    bound = 1.0 + 0.5 * np.exp(-np.arange(20000) * dt)
    worker = threading.Thread(target=ddm.fpt, args=(arr(0.1), bound, dt, 10.0))
    start = last = time.perf_counter()
    max_gap = 0.0
    worker.start()
    while worker.is_alive():
        now = time.perf_counter()
        max_gap = max(max_gap, now - last)
        last = now
    worker.join()
    duration = time.perf_counter() - start
    assert duration > 0.05, "computation too short to test GIL release"
    assert max_gap < 0.25 * duration


# ---------------------------------------------------------------------------
# Example script
# ---------------------------------------------------------------------------

EXAMPLE = pathlib.Path(__file__).parents[1] / "ddmmodule_example.py"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="example script not found")
def test_example_script_runs(tmp_path):
    result = subprocess.run([sys.executable, "-I", str(EXAMPLE)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "fpt_full()" in result.stdout and "rand_asym()" in result.stdout
