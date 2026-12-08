/*
 * Python wrapper to ddm_fpt_lib
 *
 * See README.md for documentation.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include "../src/ddm_fpt_lib.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <memory>
#include <new>
#include <random>
#include <string>

/* PyArg_ParseTupleAndKeywords() expects a non-const keyword list before
 * Python 3.13, even though it does not modify it */
#define KWLIST(kwlist) const_cast<char**>(kwlist)


namespace {

/* owned reference to a Python object, released when going out of scope */
class PyRef {
public:
    explicit PyRef(PyObject* obj = nullptr) : obj_(obj) {}
    ~PyRef() { Py_XDECREF(obj_); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;

    PyObject* get() const { return obj_; }
    void reset(PyObject* obj) { Py_XDECREF(obj_); obj_ = obj; }
    explicit operator bool() const { return obj_ != nullptr; }

private:
    PyObject* obj_;
};


/* Non-empty 1D array of doubles, converted from a Python object.
 *
 * Accepts scalars and any array-like object (NumPy arrays, lists, ...) whose
 * elements can be converted to double, and that contains only finite values.
 * The data is copied only if needed to get a contiguous, aligned array of
 * native doubles. */
class InputArray {
public:
    /* returns false and sets a Python exception if conversion fails */
    bool convert(PyObject* obj, const char* name)
    {
        arr_.reset(PyArray_FROMANY(obj, NPY_DOUBLE, 0, 0, NPY_ARRAY_IN_ARRAY));
        if (!arr_) return false;
        PyArrayObject* a = reinterpret_cast<PyArrayObject*>(arr_.get());
        if (PyArray_NDIM(a) > 1) {
            PyErr_Format(PyExc_ValueError, "%s must be a scalar or 1D array", name);
            return false;
        }
        const npy_intp size = PyArray_SIZE(a);
        if (size == 0) {
            PyErr_Format(PyExc_ValueError, "%s must not be empty", name);
            return false;
        }
        if (size > INT_MAX) {
            PyErr_Format(PyExc_ValueError, "%s has too many elements", name);
            return false;
        }
        const double* data = static_cast<double*>(PyArray_DATA(a));
        for (npy_intp i = 0; i < size; ++i)
            if (!std::isfinite(data[i])) {
                PyErr_Format(PyExc_ValueError, "%s must be finite (no NaN or inf)", name);
                return false;
            }
        ext_ = ExtArray(ExtArray::shared_noowner(const_cast<double*>(data)),
                        static_cast<int>(size));
        return true;
    }

    const ExtArray& ext() const { return ext_; }
    double operator[](int i) const { return ext_[i]; }
    int size() const { return ext_.size(); }

private:
    PyRef arr_;
    ExtArray ext_ = ExtArray::const_array(0.0);
};


/* pair of 1D output arrays of given size and types */
class OutputArrays {
public:
    OutputArrays(npy_intp n, int type1, int type2)
    : n_(n), a1_(PyArray_SimpleNew(1, &n_, type1)),
      a2_(a1_ ? PyArray_SimpleNew(1, &n_, type2) : nullptr) {}

    /* false if allocation failed, with Python exception set */
    explicit operator bool() const { return a1_ && a2_; }

    void* data1() const { return PyArray_DATA(reinterpret_cast<PyArrayObject*>(a1_.get())); }
    void* data2() const { return PyArray_DATA(reinterpret_cast<PyArrayObject*>(a2_.get())); }

    /* returns new reference to tuple (array1, array2) */
    PyObject* tuple() const { return PyTuple_Pack(2, a1_.get(), a2_.get()); }

private:
    npy_intp n_;
    PyRef a1_, a2_;
};


/* ExtArray using the given output memory of n doubles */
ExtArray output_ext(void* data, int n)
{
    return ExtArray(ExtArray::shared_noowner(static_cast<double*>(data)), 0.0, n);
}


/* Runs f() with the GIL released, such that other Python threads can run
 * concurrently. Converts C++ exceptions into Python exceptions. Returns
 * false if f() threw an exception. f() must not call the Python C API. */
template <typename F>
bool run_without_gil(F f)
{
    enum { SUCCESS, NO_MEMORY, FAILURE } status = SUCCESS;
    std::string what;
    Py_BEGIN_ALLOW_THREADS
    try {
        f();
    } catch (const std::bad_alloc&) {
        status = NO_MEMORY;
    } catch (const std::exception& e) {
        status = FAILURE;
        try { what = e.what(); } catch (...) {}
    } catch (...) {
        status = FAILURE;
    }
    Py_END_ALLOW_THREADS
    if (status == NO_MEMORY) {
        PyErr_NoMemory();
        return false;
    } else if (status == FAILURE) {
        PyErr_Format(PyExc_RuntimeError, "computation failed: %s", what.c_str());
        return false;
    }
    return true;
}


/* argument checks; each returns false and sets a Python exception on failure */

bool check_dt(double dt)
{
    if (!(dt > 0.0 && std::isfinite(dt))) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be finite and larger than 0");
        return false;
    }
    return true;
}

/* checks dt and tmax, and sets n_max to the number of time steps */
bool check_dt_tmax(double dt, double t_max, int& n_max)
{
    if (!check_dt(dt)) return false;
    if (!(t_max > 0.0)) {
        PyErr_SetString(PyExc_ValueError, "tmax needs to be larger than 0");
        return false;
    }
    const double n_steps = std::ceil(t_max / dt);
    if (!(n_steps <= INT_MAX)) {
        PyErr_SetString(PyExc_ValueError, "tmax / dt is too large");
        return false;
    }
    /* at least one step, even if tmax / dt underflows to 0 */
    n_max = std::max(static_cast<int>(n_steps), 1);
    return true;
}

bool check_n(int n)
{
    if (n <= 0) {
        PyErr_SetString(PyExc_ValueError, "n needs to be larger than 0");
        return false;
    }
    return true;
}

/* checks that the initial bounds are below / above 0 */
bool check_bounds(double b_lo0, const char* name_lo, double b_up0, const char* name_up)
{
    if (!(b_lo0 < 0.0)) {
        PyErr_Format(PyExc_ValueError, "%s[0] needs to be negative", name_lo);
        return false;
    }
    if (!(b_up0 > 0.0)) {
        PyErr_Format(PyExc_ValueError, "%s[0] needs to be positive", name_up);
        return false;
    }
    return true;
}

bool check_bound(double bound0)
{
    if (!(bound0 > 0.0)) {
        PyErr_SetString(PyExc_ValueError, "bound[0] needs to be positive");
        return false;
    }
    return true;
}


/* computes densities of dm in n_max steps into g1 / g2, normalised if mnorm */
void compute_pdf(DMBase& dm, int n_max, bool mnorm, void* g1_data, void* g2_data)
{
    ExtArray g1 = output_ext(g1_data, n_max);
    ExtArray g2 = output_ext(g2_data, n_max);
    dm.pdfseq(n_max, g1, g2);
    if (mnorm) dm.mnorm(g1, g2);
}

/* draws n samples from dm into t / b, seeded from random device if seed = 0 */
void draw_samples(DMBase& dm, int n, int seed, void* t_data, void* b_data)
{
    double* t = static_cast<double*>(t_data);
    npy_bool* b = static_cast<npy_bool*>(b_data);
    DMBase::rngeng_t rngeng;
    if (seed == 0) rngeng.seed(std::random_device()());
    else rngeng.seed(seed);
    for (int i = 0; i < n; ++i) {
        const DMSample s = dm.rand(rngeng);
        t[i] = s.t();
        b[i] = s.upper_bound() ? NPY_TRUE : NPY_FALSE;
    }
}

}  // namespace


/* fpt(mu, bound, dt, tmax, mnorm=False) */
static PyObject* ddmmod_fpt(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    static const char* kwlist[] = {"mu", "bound", "dt", "tmax", "mnorm", NULL};
    PyObject *mu_obj, *bound_obj;
    double dt, t_max;
    int mnorm = 0, n_max = 0;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOdd|p", KWLIST(kwlist),
                                     &mu_obj, &bound_obj, &dt, &t_max, &mnorm))
        return NULL;
    InputArray mu, bound;
    if (!mu.convert(mu_obj, "mu") || !bound.convert(bound_obj, "bound") ||
        !check_dt_tmax(dt, t_max, n_max) || !check_bound(bound[0]))
        return NULL;

    OutputArrays g(n_max, NPY_DOUBLE, NPY_DOUBLE);
    if (!g) return NULL;
    if (!run_without_gil([&] {
            std::unique_ptr<DMBase> dm(DMBase::create(mu.ext(), bound.ext(), dt));
            compute_pdf(*dm, n_max, mnorm, g.data1(), g.data2());
        }))
        return NULL;
    return g.tuple();
}


/* fpt_w(a, k, bound, dt, tmax, mnorm=False) */
static PyObject* ddmmod_fpt_w(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    static const char* kwlist[] = {"a", "k", "bound", "dt", "tmax", "mnorm", NULL};
    PyObject *a_obj, *bound_obj;
    double k, dt, t_max;
    int mnorm = 0, n_max = 0;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OdOdd|p", KWLIST(kwlist),
                                     &a_obj, &k, &bound_obj, &dt, &t_max, &mnorm))
        return NULL;
    InputArray a, bound;
    if (!a.convert(a_obj, "a") || !bound.convert(bound_obj, "bound") ||
        !check_dt_tmax(dt, t_max, n_max) || !check_bound(bound[0]))
        return NULL;
    if (!std::isfinite(k)) {
        PyErr_SetString(PyExc_ValueError, "k needs to be finite");
        return NULL;
    }

    OutputArrays g(n_max, NPY_DOUBLE, NPY_DOUBLE);
    if (!g) return NULL;
    if (!run_without_gil([&] {
            std::unique_ptr<DMBase> dm(DMBase::createw(a.ext(), bound.ext(), k, dt));
            compute_pdf(*dm, n_max, mnorm, g.data1(), g.data2());
        }))
        return NULL;
    return g.tuple();
}


/* fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt, tmax,
 *          inv_leak=0.0, mnorm=False) */
static PyObject* ddmmod_fpt_full(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    static const char* kwlist[] = {"mu", "sig2", "b_lo", "b_up", "b_lo_deriv",
                                   "b_up_deriv", "dt", "tmax", "inv_leak", "mnorm", NULL};
    PyObject *mu_obj, *sig2_obj, *b_lo_obj, *b_up_obj, *b_lo_deriv_obj, *b_up_deriv_obj;
    double dt, t_max, inv_leak = 0.0;
    int mnorm = 0, n_max = 0;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOOOOOdd|dp", KWLIST(kwlist),
                                     &mu_obj, &sig2_obj, &b_lo_obj, &b_up_obj,
                                     &b_lo_deriv_obj, &b_up_deriv_obj,
                                     &dt, &t_max, &inv_leak, &mnorm))
        return NULL;
    InputArray mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv;
    if (!mu.convert(mu_obj, "mu") || !sig2.convert(sig2_obj, "sig2") ||
        !b_lo.convert(b_lo_obj, "b_lo") || !b_up.convert(b_up_obj, "b_up") ||
        !b_lo_deriv.convert(b_lo_deriv_obj, "b_lo_deriv") ||
        !b_up_deriv.convert(b_up_deriv_obj, "b_up_deriv") ||
        !check_dt_tmax(dt, t_max, n_max) ||
        !check_bounds(b_lo[0], "b_lo", b_up[0], "b_up"))
        return NULL;
    for (int i = 0; i < sig2.size(); ++i)
        if (!(sig2[i] > 0.0)) {
            PyErr_SetString(PyExc_ValueError, "sig2 needs to be positive");
            return NULL;
        }
    if (!(inv_leak >= 0.0 && std::isfinite(inv_leak))) {
        PyErr_SetString(PyExc_ValueError, "inv_leak needs to be finite and non-negative");
        return NULL;
    }

    OutputArrays g(n_max, NPY_DOUBLE, NPY_DOUBLE);
    if (!g) return NULL;
    if (!run_without_gil([&] {
            std::unique_ptr<DMBase> dm(inv_leak > 0.0 ?
                DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                               b_lo_deriv.ext(), b_up_deriv.ext(), dt, inv_leak) :
                DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                               b_lo_deriv.ext(), b_up_deriv.ext(), dt));
            compute_pdf(*dm, n_max, mnorm, g.data1(), g.data2());
        }))
        return NULL;
    return g.tuple();
}


/* rand_sym(mu, bound, dt, n, seed=0) */
static PyObject* ddmmod_rand_sym(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    static const char* kwlist[] = {"mu", "bound", "dt", "n", "seed", NULL};
    PyObject *mu_obj, *bound_obj;
    double dt;
    int n, seed = 0;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOdi|i", KWLIST(kwlist),
                                     &mu_obj, &bound_obj, &dt, &n, &seed))
        return NULL;
    InputArray mu, bound;
    if (!mu.convert(mu_obj, "mu") || !bound.convert(bound_obj, "bound") ||
        !check_dt(dt) || !check_n(n) || !check_bound(bound[0]))
        return NULL;

    OutputArrays out(n, NPY_DOUBLE, NPY_BOOL);
    if (!out) return NULL;
    if (!run_without_gil([&] {
            std::unique_ptr<DMBase> dm(DMBase::create(mu.ext(), bound.ext(), dt));
            draw_samples(*dm, n, seed, out.data1(), out.data2());
        }))
        return NULL;
    return out.tuple();
}


/* rand_asym(mu, b_lo, b_up, dt, n, seed=0) */
static PyObject* ddmmod_rand_asym(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    static const char* kwlist[] = {"mu", "b_lo", "b_up", "dt", "n", "seed", NULL};
    PyObject *mu_obj, *b_lo_obj, *b_up_obj;
    double dt;
    int n, seed = 0;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "OOOdi|i", KWLIST(kwlist),
                                     &mu_obj, &b_lo_obj, &b_up_obj, &dt, &n, &seed))
        return NULL;
    InputArray mu, b_lo, b_up;
    if (!mu.convert(mu_obj, "mu") || !b_lo.convert(b_lo_obj, "b_lo") ||
        !b_up.convert(b_up_obj, "b_up") || !check_dt(dt) || !check_n(n) ||
        !check_bounds(b_lo[0], "b_lo", b_up[0], "b_up"))
        return NULL;

    OutputArrays out(n, NPY_DOUBLE, NPY_BOOL);
    if (!out) return NULL;
    if (!run_without_gil([&] {
            std::unique_ptr<DMBase> dm(DMBase::create(
                mu.ext(), ExtArray::const_array(1.0), b_lo.ext(), b_up.ext(),
                ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt));
            draw_samples(*dm, n, seed, out.data1(), out.data2());
        }))
        return NULL;
    return out.tuple();
}


/* methods table, with docstrings that start with signatures for introspection */
PyDoc_STRVAR(fpt_doc,
"fpt($module, /, mu, bound, dt, tmax, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for symmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW starts at x = 0 and has bounds at\n"
"-bound(t) and bound(t), with bound[0] > 0. mu and bound are scalars or 1D\n"
"array-likes (e.g., NumPy arrays or lists) in steps of dt, starting at time\n"
"0, whose last element is repeated if they are shorter than required. All\n"
"arguments need to be finite.\n"
"\n"
"Returns the tuple (g1, g2) of NumPy arrays with the densities at the upper\n"
"and lower bound at times dt, 2 dt, ..., n dt, with n = max(1, ceil(tmax /\n"
"dt)). If mnorm is true, negative densities are set to 0, and the densities\n"
"are normalised to integrate to 1, by adding the missing mass to their last\n"
"elements, or by scaling them if there is excess mass, such that the ratio\n"
"between the masses at both bounds remains unchanged. Without any mass, this\n"
"ratio is undefined, and the mass is split equally between both bounds.");

PyDoc_STRVAR(fpt_w_doc,
"fpt_w($module, /, a, k, bound, dt, tmax, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for weighted accumulation.\n"
"\n"
"The diffusion model dx = a(t) (k a(t) dt + dW) starts at x = 0 and has\n"
"bounds at -bound(t) and bound(t), with bound[0] > 0. a and bound are\n"
"scalars or 1D array-likes (e.g., NumPy arrays or lists) in steps of dt,\n"
"starting at time 0, whose last element is repeated if they are shorter than\n"
"required. The weights a can be 0 at some or all times. All arguments need\n"
"to be finite.\n"
"\n"
"Returns the tuple (g1, g2) of NumPy arrays with the densities at the upper\n"
"and lower bound, as for fpt(). mnorm is as for fpt().");

PyDoc_STRVAR(fpt_full_doc,
"fpt_full($module, /, mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt, tmax,\n"
"         inv_leak=0.0, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for the general diffusion model.\n"
"\n"
"The diffusion model dx = (mu(t) - inv_leak x) dt + sqrt(sig2(t)) dW starts\n"
"at x = 0 and has lower bound b_lo(t), with b_lo[0] < 0, and upper bound\n"
"b_up(t), with b_up[0] > 0, whose time derivatives are b_lo_deriv(t) and\n"
"b_up_deriv(t). The variance sig2(t) needs to be positive. All of these are\n"
"scalars or 1D array-likes (e.g., NumPy arrays or lists) in steps of dt,\n"
"starting at time 0, whose last element is repeated if they are shorter than\n"
"required. inv_leak >= 0 is the inverse time constant of leaky integration,\n"
"with inv_leak = 0 (the default) for no leak. All arguments need to be\n"
"finite.\n"
"\n"
"Returns the tuple (g1, g2) of NumPy arrays with the densities at the upper\n"
"and lower bound, as for fpt(). mnorm is as for fpt().");

PyDoc_STRVAR(rand_sym_doc,
"rand_sym($module, /, mu, bound, dt, n, seed=0)\n"
"--\n"
"\n"
"Draws first-passage time and bound samples for symmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW starts at x = 0 and has bounds at\n"
"-bound(t) and bound(t), with bound[0] > 0. mu and bound are scalars or 1D\n"
"array-likes (e.g., NumPy arrays or lists) in steps of dt, starting at time\n"
"0, whose last element is repeated beyond their size. All arguments need to\n"
"be finite. If mu and bound have a single element, fast exact sampling is\n"
"used. Otherwise, trajectories are simulated in steps of dt, which overshoot\n"
"the bounds, and so bias first-passage times upwards by O(sqrt(dt)).\n"
"\n"
"Returns the tuple (t, b) of NumPy arrays with n first-passage times, and\n"
"booleans that are true if the upper bound was hit. If seed is 0, the random\n"
"number generator is seeded from the system's random source. Otherwise,\n"
"samples are reproducible for a given seed.");

PyDoc_STRVAR(rand_asym_doc,
"rand_asym($module, /, mu, b_lo, b_up, dt, n, seed=0)\n"
"--\n"
"\n"
"Draws first-passage time and bound samples for asymmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW starts at x = 0 and has lower bound\n"
"b_lo(t), with b_lo[0] < 0, and upper bound b_up(t), with b_up[0] > 0. mu,\n"
"b_lo and b_up are scalars or 1D array-likes (e.g., NumPy arrays or lists) in\n"
"steps of dt, starting at time 0, whose last element is repeated beyond their\n"
"size. All arguments need to be finite. If mu, b_lo and b_up have a single\n"
"element, fast exact sampling is used. Otherwise, trajectories are simulated\n"
"as for rand_sym().\n"
"\n"
"Returns the tuple (t, b) of NumPy arrays with n first-passage times, and\n"
"booleans that are true if the upper bound was hit. If seed is 0, the random\n"
"number generator is seeded from the system's random source. Otherwise,\n"
"samples are reproducible for a given seed.");

static PyMethodDef DDMMethods[] = {
    {"fpt", (PyCFunction)(void(*)(void)) ddmmod_fpt, METH_VARARGS | METH_KEYWORDS,
     fpt_doc},
    {"fpt_w", (PyCFunction)(void(*)(void)) ddmmod_fpt_w, METH_VARARGS | METH_KEYWORDS,
     fpt_w_doc},
    {"fpt_full", (PyCFunction)(void(*)(void)) ddmmod_fpt_full, METH_VARARGS | METH_KEYWORDS,
     fpt_full_doc},
    {"rand_sym", (PyCFunction)(void(*)(void)) ddmmod_rand_sym, METH_VARARGS | METH_KEYWORDS,
     rand_sym_doc},
    {"rand_asym", (PyCFunction)(void(*)(void)) ddmmod_rand_asym, METH_VARARGS | METH_KEYWORDS,
     rand_asym_doc},
    {NULL, NULL, 0, NULL}
};


/* module initialisation (multi-phase, PEP 489) */
#ifndef DDM_VERSION
#define DDM_VERSION "unknown"
#endif

static int ddm_exec(PyObject* module)
{
    if (PyArray_ImportNumPyAPI() < 0) return -1;
    if (PyModule_AddStringConstant(module, "__version__", DDM_VERSION) < 0)
        return -1;
    return 0;
}

static PyModuleDef_Slot ddm_slots[] = {
    {Py_mod_exec, (void*) ddm_exec},
#if PY_VERSION_HEX >= 0x030C0000
    /* NumPy does not support sub-interpreters */
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030D0000
    /* the module has no global state, and each call uses its own objects */
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

PyDoc_STRVAR(ddm_doc,
"First-passage time densities and samples of drift-diffusion models.\n"
"\n"
"Functions to compute first-passage time densities: fpt, fpt_w, fpt_full.\n"
"Functions to draw first-passage time and bound samples: rand_sym, rand_asym.\n"
"\n"
"See https://github.com/jdrugo/dm for documentation.");

static struct PyModuleDef ddmmodule = {
    PyModuleDef_HEAD_INIT,
    "ddm",          /* name of module */
    ddm_doc,        /* module documentation */
    0,              /* no per-module state */
    DDMMethods,
    ddm_slots,
    NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit_ddm(void)
{
    return PyModuleDef_Init(&ddmmodule);
}
