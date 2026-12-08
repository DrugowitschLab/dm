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

/* PyArg_ParseTupleAndKeywords() expects a non-const keyword list before
 * Python 3.13, even though it does not modify it */
#define KWLIST(kwlist) const_cast<char**>(kwlist)


/* evaluates if given array is non-empty 1D NumPy with double elements */
int is1DDoubleArray(PyArrayObject* x)
{
    if (!(PyArray_NDIM(x) == 1 && PyArray_DIM(x, 0) > 0 &&
          PyArray_TYPE(x) == NPY_DOUBLE)) {
        PyErr_SetString(PyExc_ValueError,
                        "Array(s) must be non-empty 1D array of type Float");
        return 0;
    } else
        return 1;
}


/* method fpt(mu, bound, dt, tmax, ...) */
static PyObject* ddmmod_fpt(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    /* process arguments */
    PyArrayObject *py_mu, *py_bound;
    double dt, t_max;
    PyObject* mnorm_obj = NULL;
    static const char* kwlist[] = {"mu", "bound", "dt", "tmax", "mnorm", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O!O!dd|O", KWLIST(kwlist), 
                                     &PyArray_Type, &py_mu, &PyArray_Type, &py_bound,
                                     &dt, &t_max, &mnorm_obj))
        return NULL;
    if (!(is1DDoubleArray(py_mu) && is1DDoubleArray(py_bound)))
        return NULL;
    if (dt <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be larger than 0");
        return NULL;
    }
    if (t_max <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "tmax needs to be larger than 0");
        return NULL;
    }
    bool mnorm_bool = (mnorm_obj != NULL && PyObject_IsTrue(mnorm_obj) == 1);
    ExtArray mu(ExtArray::shared_noowner((double*) PyArray_DATA(py_mu)),
                PyArray_DIM(py_mu, 0));
    ExtArray bound(ExtArray::shared_noowner((double*) PyArray_DATA(py_bound)),
                   PyArray_DIM(py_bound, 0));

    /* get output length and reserve space */
    int n_max = (int) ceil(t_max / dt);
    npy_intp out_size[1] = { n_max };
    //out_size[0] = n_max;
    PyObject* py_g1 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g1 == NULL) return NULL;
    PyObject* py_g2 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g2 == NULL) {
        Py_DECREF(py_g1);
        return NULL;
    }
    ExtArray g1(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g1)), n_max);
    ExtArray g2(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g2)), n_max);

    /* compute pdf */
    DMBase* dm = DMBase::create(mu, bound, dt);
    dm->pdfseq(n_max, g1, g2);
    if (mnorm_bool) dm->mnorm(g1, g2);
    delete dm;

    /* create tuple to return */
    PyObject* py_tuple = PyTuple_New(2);
    if (py_tuple == NULL) goto memory_fail;
    PyTuple_SET_ITEM(py_tuple, 0, py_g1);
    PyTuple_SET_ITEM(py_tuple, 1, py_g2);
    return py_tuple;

memory_fail:
    Py_DECREF(py_g1);
    Py_DECREF(py_g2);
    PyErr_SetString(PyExc_MemoryError, "out of memory");
    return NULL;
}


/* method fpt_w(a, k, bound, dt, tmax, ...) */
static PyObject* ddmmod_fpt_w(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    /* process arguments */
    static const char* kwlist[] = {"a", "k", "bound", "dt", "tmax", "mnorm", NULL};
    PyArrayObject *py_a, *py_bound;
    double k, dt, t_max;
    PyObject* mnorm_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O!dO!dd|O", KWLIST(kwlist), 
                                     &PyArray_Type, &py_a, &k, &PyArray_Type, &py_bound,
                                     &dt, &t_max, &mnorm_obj))
        return NULL;
    if (!(is1DDoubleArray(py_a) && is1DDoubleArray(py_bound)))
        return NULL;
    if (dt <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be larger than 0");
        return NULL;
    }
    if (t_max <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "tmax needs to be larger than 0");
        return NULL;
    }
    bool mnorm_bool = (mnorm_obj != NULL && PyObject_IsTrue(mnorm_obj) == 1);
    ExtArray a(ExtArray::shared_noowner((double*) PyArray_DATA(py_a)),
                PyArray_DIM(py_a, 0));
    ExtArray bound(ExtArray::shared_noowner((double*) PyArray_DATA(py_bound)),
                   PyArray_DIM(py_bound, 0));

    /* get output length and reserve space */
    int n_max = (int) ceil(t_max / dt);
    npy_intp out_size[1] = { n_max };
    PyObject* py_g1 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g1 == NULL) return NULL;
    PyObject* py_g2 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g2 == NULL) {
        Py_DECREF(py_g1);
        return NULL;
    }
    ExtArray g1(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g1)), n_max);
    ExtArray g2(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g2)), n_max);

    /* compute fpt */
    DMBase* dm = DMBase::createw(a, bound, k, dt);
    dm->pdfseq(n_max, g1, g2);
    if (mnorm_bool) dm->mnorm(g1, g2);
    delete dm;

    /* create tuple to return */
    PyObject* py_tuple = PyTuple_New(2);
    if (py_tuple == NULL) goto memory_fail;
    PyTuple_SET_ITEM(py_tuple, 0, py_g1);
    PyTuple_SET_ITEM(py_tuple, 1, py_g2);
    return py_tuple;

memory_fail:
    Py_DECREF(py_g1);
    Py_DECREF(py_g2);
    PyErr_SetString(PyExc_MemoryError, "out of memory");
    return NULL;
}


/* method fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt, tmax,
 *                 [inv_leak, mnorm]) */
static PyObject* ddmmod_fpt_full(PyObject* /* self */, PyObject* args, PyObject* keywds)
{
    /* process arguments */
    static const char* kwlist[] = {"mu", "sig2", "b_lo", "b_up", "b_lo_deriv",
                             "b_up_deriv", "dt", "tmax", "inv_leak", "mnorm", NULL};
    PyArrayObject *py_mu, *py_sig2, *py_b_lo, *py_b_up, *py_b_lo_deriv, *py_b_up_deriv;
    double dt, t_max, inv_leak = 0.0;
    PyObject* mnorm_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, keywds, "O!O!O!O!O!O!dd|dO", KWLIST(kwlist), 
                                     &PyArray_Type, &py_mu,
                                     &PyArray_Type, &py_sig2,
                                     &PyArray_Type, &py_b_lo,
                                     &PyArray_Type, &py_b_up,
                                     &PyArray_Type, &py_b_lo_deriv,
                                     &PyArray_Type, &py_b_up_deriv,
                                     &dt, &t_max, &inv_leak, &mnorm_obj))
        return NULL;
    if (!(is1DDoubleArray(py_mu) && is1DDoubleArray(py_sig2) &&
          is1DDoubleArray(py_b_lo) && is1DDoubleArray(py_b_up) &&
          is1DDoubleArray(py_b_lo_deriv) && is1DDoubleArray(py_b_up_deriv)))
        return NULL;
    if (dt <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be larger than 0");
        return NULL;
    }
    if (t_max <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "tmax needs to be larger than 0");
        return NULL;
    }
    if (inv_leak < 0.0) {
        PyErr_SetString(PyExc_ValueError, "inv_leak needs to be non-negative");
        return NULL;
    }
    bool mnorm_bool = (mnorm_obj != NULL && PyObject_IsTrue(mnorm_obj) == 1);
    ExtArray mu(ExtArray::shared_noowner((double*) PyArray_DATA(py_mu)),
                PyArray_DIM(py_mu, 0));
    ExtArray sig2(ExtArray::shared_noowner((double*) PyArray_DATA(py_sig2)),
                  PyArray_DIM(py_sig2, 0));
    ExtArray b_lo(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_lo)),
                  PyArray_DIM(py_b_lo, 0));
    ExtArray b_up(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_up)),
                  PyArray_DIM(py_b_up, 0));
    ExtArray b_lo_deriv(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_lo_deriv)),
                        PyArray_DIM(py_b_lo_deriv, 0));
    ExtArray b_up_deriv(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_up_deriv)),
                        PyArray_DIM(py_b_up_deriv, 0));

    /* get output length and reserve space */
    int n_max = (int) ceil(t_max / dt);
    npy_intp out_size[1] = { n_max };
    PyObject* py_g1 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g1 == NULL) return NULL;
    PyObject* py_g2 = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_g2 == NULL) {
        Py_DECREF(py_g1);
        return NULL;
    }
    ExtArray g1(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g1)), n_max);
    ExtArray g2(ExtArray::shared_noowner(
        (double*) PyArray_DATA((PyArrayObject*) py_g2)), n_max);


    /* compute fpt */
    DMBase* dm = nullptr;
    if (inv_leak > 0.0)
        dm = DMBase::create(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv,
                            dt, inv_leak);
    else
        dm = DMBase::create(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt);
    dm->pdfseq(n_max, g1, g2);
    if (mnorm_bool) dm->mnorm(g1, g2);
    delete dm;

    /* create tuple to return */
    PyObject* py_tuple = PyTuple_New(2);
    if (py_tuple == NULL) goto memory_fail;
    PyTuple_SET_ITEM(py_tuple, 0, py_g1);
    PyTuple_SET_ITEM(py_tuple, 1, py_g2);
    return py_tuple;

memory_fail:
    Py_DECREF(py_g1);
    Py_DECREF(py_g2);
    PyErr_SetString(PyExc_MemoryError, "out of memory");
    return NULL;
}


/* method (t, b) = rand_sym(mu, bound, dt, n[, seed]) */
static PyObject* ddmmod_rand_sym(PyObject* /* self */, PyObject* args)
{
    /* process arguments */
    PyArrayObject *py_mu, *py_bound;
    double dt;
    int n, rngseed = 0;
    if (!PyArg_ParseTuple(args, "O!O!di|i", &PyArray_Type, &py_mu,
                          &PyArray_Type, &py_bound, &dt, &n, &rngseed))
        return NULL;
    if (!(is1DDoubleArray(py_mu) && is1DDoubleArray(py_bound)))
        return NULL;
    if (dt <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be larger than 0");
        return NULL;
    }
    if (n <= 0) {
        PyErr_SetString(PyExc_ValueError, "n needs to be larger than 0");
        return NULL;
    }
    ExtArray mu(ExtArray::shared_noowner((double*) PyArray_DATA(py_mu)),
                PyArray_DIM(py_mu, 0));
    ExtArray bound(ExtArray::shared_noowner((double*) PyArray_DATA(py_bound)),
                   PyArray_DIM(py_bound, 0));

    /* get output length and reserve space */
    npy_intp out_size[1] = { n };
    PyObject* py_t = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_t == NULL) return NULL;
    PyObject* py_b = PyArray_SimpleNew(1, out_size, NPY_BOOL);
    if (py_b == NULL) {
        Py_DECREF(py_t);
        return NULL;
    }
    npy_double* t = (npy_double*) PyArray_DATA((PyArrayObject*) py_t);
    npy_bool* b = (npy_bool*) PyArray_DATA((PyArrayObject*) py_b);

    /* perform sampling */
    DMBase* dm = DMBase::create(mu, bound, dt);
    DMBase::rngeng_t rngeng;
    if (rngseed == 0) rngeng.seed(std::random_device()());
    else rngeng.seed(rngseed);
    for (int i = 0; i < n; ++i) {
        DMSample s = dm->rand(rngeng);
        t[i] = s.t();
        b[i] = s.upper_bound() ? NPY_TRUE : NPY_FALSE;
    }
    delete dm;

    /* create tuple to return */
    PyObject* py_tuple = PyTuple_New(2);
    if (py_tuple == NULL) goto memory_fail;
    PyTuple_SET_ITEM(py_tuple, 0, py_t);
    PyTuple_SET_ITEM(py_tuple, 1, py_b);
    return py_tuple;

memory_fail:
    Py_DECREF(py_t);
    Py_DECREF(py_b);
    PyErr_SetString(PyExc_MemoryError, "out of memory");
    return NULL;
}


/* method (t, b) = rand_asym(mu, b_lo, b_up, dt, n[, seed]) */
static PyObject* ddmmod_rand_asym(PyObject* /* self */, PyObject* args)
{
    /* process arguments */
    PyArrayObject *py_mu, *py_b_lo, *py_b_up;
    double dt;
    int n, rngseed = 0;
    if (!PyArg_ParseTuple(args, "O!O!O!di|i", &PyArray_Type, &py_mu,
                          &PyArray_Type, &py_b_lo, &PyArray_Type, &py_b_up,
                          &dt, &n, &rngseed))
        return NULL;
    if (!(is1DDoubleArray(py_mu) && 
          is1DDoubleArray(py_b_lo) && is1DDoubleArray(py_b_up)))
        return NULL;
    if (dt <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "dt needs to be larger than 0");
        return NULL;
    }
    if (n <= 0) {
        PyErr_SetString(PyExc_ValueError, "n needs to be larger than 0");
        return NULL;
    }
    ExtArray mu(ExtArray::shared_noowner((double*) PyArray_DATA(py_mu)),
                PyArray_DIM(py_mu, 0));
    ExtArray b_lo(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_lo)),
                   PyArray_DIM(py_b_lo, 0));
    ExtArray b_up(ExtArray::shared_noowner((double*) PyArray_DATA(py_b_up)),
                   PyArray_DIM(py_b_up, 0));
    if (b_lo[0] >= 0.0) {
        PyErr_SetString(PyExc_ValueError, "b_lo[0] needs to be negative");
        return NULL;
    }
    if (b_up[0] <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "b_up[0] needs to be positive");
        return NULL;
    }

    /* get output length and reserve space */
    npy_intp out_size[1] = { n };
    PyObject* py_t = PyArray_SimpleNew(1, out_size, NPY_DOUBLE);
    if (py_t == NULL) return NULL;
    PyObject* py_b = PyArray_SimpleNew(1, out_size, NPY_BOOL);
    if (py_b == NULL) {
        Py_DECREF(py_t);
        return NULL;
    }
    npy_double* t = (npy_double*) PyArray_DATA((PyArrayObject*) py_t);
    npy_bool* b = (npy_bool*) PyArray_DATA((PyArrayObject*) py_b);

    /* perform sampling */
    DMBase* dm = DMBase::create(mu, ExtArray::const_array(1.0), b_lo, b_up,
                                ExtArray::const_array(0.0), ExtArray::const_array(0.0), dt);
    DMBase::rngeng_t rngeng;
    if (rngseed == 0) rngeng.seed(std::random_device()());
    else rngeng.seed(rngseed);
    for (int i = 0; i < n; ++i) {
        DMSample s = dm->rand(rngeng);
        t[i] = s.t();
        b[i] = s.upper_bound() ? NPY_TRUE : NPY_FALSE;
    }
    delete dm;

    /* create tuple to return */
    PyObject* py_tuple = PyTuple_New(2);
    if (py_tuple == NULL) goto memory_fail;
    PyTuple_SET_ITEM(py_tuple, 0, py_t);
    PyTuple_SET_ITEM(py_tuple, 1, py_b);
    return py_tuple;

memory_fail:
    Py_DECREF(py_t);
    Py_DECREF(py_b);
    PyErr_SetString(PyExc_MemoryError, "out of memory");
    return NULL;
}

/* methods table, with docstrings that start with signatures for introspection */
PyDoc_STRVAR(fpt_doc,
"fpt($module, /, mu, bound, dt, tmax, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for symmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW has bounds at -bound(t) and bound(t).\n"
"mu and bound are 1D float NumPy arrays in steps of dt, whose last element is\n"
"repeated if they are shorter than the returned densities. Returns the tuple\n"
"(g1, g2) of densities at the upper and lower bound, in steps of dt up to\n"
"time tmax. If mnorm is true, the densities are normalised to integrate to 1.");

PyDoc_STRVAR(fpt_w_doc,
"fpt_w($module, /, a, k, bound, dt, tmax, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for weighted accumulation.\n"
"\n"
"The diffusion model dx = a(t) (k a(t) dt + dW) has bounds at -bound(t) and\n"
"bound(t). a and bound are 1D float NumPy arrays in steps of dt, whose last\n"
"element is repeated if they are shorter than the returned densities. Returns\n"
"the tuple (g1, g2) of densities at the upper and lower bound, in steps of dt\n"
"up to time tmax. If mnorm is true, the densities are normalised to integrate\n"
"to 1.");

PyDoc_STRVAR(fpt_full_doc,
"fpt_full($module, /, mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, dt, tmax,\n"
"         inv_leak=0.0, mnorm=False)\n"
"--\n"
"\n"
"Computes the first-passage time densities for the general diffusion model.\n"
"\n"
"The diffusion model dx = (mu(t) - inv_leak x) dt + sqrt(sig2(t)) dW has\n"
"lower bound b_lo(t) and upper bound b_up(t), whose time derivatives are\n"
"b_lo_deriv(t) and b_up_deriv(t). All of these are 1D float NumPy arrays in\n"
"steps of dt, whose last element is repeated if they are shorter than the\n"
"returned densities. Returns the tuple (g1, g2) of densities at the upper and\n"
"lower bound, in steps of dt up to time tmax. If mnorm is true, the densities\n"
"are normalised to integrate to 1.");

PyDoc_STRVAR(rand_sym_doc,
"rand_sym($module, mu, bound, dt, n, seed=0, /)\n"
"--\n"
"\n"
"Draws first-passage time and bound samples for symmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW has bounds at -bound(t) and bound(t).\n"
"mu and bound are 1D float NumPy arrays in steps of dt, whose last element is\n"
"repeated beyond their size. If both have a single element, fast exact\n"
"sampling is used; otherwise, trajectories are simulated in steps of dt.\n"
"Returns the tuple (t, b) of n first-passage times and booleans that are\n"
"true if the upper bound was hit. If seed is 0, the random number generator\n"
"is seeded from the system's random source.");

PyDoc_STRVAR(rand_asym_doc,
"rand_asym($module, mu, b_lo, b_up, dt, n, seed=0, /)\n"
"--\n"
"\n"
"Draws first-passage time and bound samples for asymmetric bounds.\n"
"\n"
"The diffusion model dx = mu(t) dt + dW has lower bound b_lo(t) < 0 and upper\n"
"bound b_up(t) > 0. mu, b_lo and b_up are 1D float NumPy arrays in steps of\n"
"dt, whose last element is repeated beyond their size. If all have a single\n"
"element, fast exact sampling is used; otherwise, trajectories are simulated\n"
"in steps of dt. Returns the tuple (t, b) of n first-passage times and\n"
"booleans that are true if the upper bound was hit. If seed is 0, the random\n"
"number generator is seeded from the system's random source.");

static PyMethodDef DDMMethods[] = {
    {"fpt", (PyCFunction)(void(*)(void)) ddmmod_fpt, METH_VARARGS | METH_KEYWORDS,
     fpt_doc},
    {"fpt_w", (PyCFunction)(void(*)(void)) ddmmod_fpt_w, METH_VARARGS | METH_KEYWORDS,
     fpt_w_doc},
    {"fpt_full", (PyCFunction)(void(*)(void)) ddmmod_fpt_full, METH_VARARGS | METH_KEYWORDS,
     fpt_full_doc},
    {"rand_sym", (PyCFunction) ddmmod_rand_sym, METH_VARARGS, rand_sym_doc},
    {"rand_asym", (PyCFunction) ddmmod_rand_asym, METH_VARARGS, rand_asym_doc},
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
