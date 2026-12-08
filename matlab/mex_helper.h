/**
 * Copyright (c) 2016 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * mex_helper.h - argument processing and computations shared by the MEX
 *                functions.
 **/

#ifndef MEX_HELPER_H
#define MEX_HELPER_H

#include "mex.h"

#include "../src/ddm_fpt_lib.h"

/* mxGetDoubles requires the interleaved complex API */
#if !defined(MX_HAS_INTERLEAVED_COMPLEX) || !MX_HAS_INTERLEAVED_COMPLEX
#error "Compile with the -R2018a option, e.g., mex -R2018a ..."
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <random>


/* vector argument, referencing the data of the MATLAB array */
struct MexVector {
    const double* data;
    int size;

    /* returns the vector as an ExtArray, without copying its data */
    ExtArray ext() const
    {
        return ExtArray(ExtArray::shared_noowner(const_cast<double*>(data)), size);
    }
    /* same, but returning last for indices beyond its size */
    ExtArray ext(double last) const
    {
        return ExtArray(ExtArray::shared_noowner(const_cast<double*>(data)), last, size);
    }
};


/* Processes the input arguments of the MEX function fname. On invalid
 * arguments, raises errors with identifiers fname:WrongInput (wrong argument
 * value), fname:WrongInputs (wrong number of arguments), and
 * fname:WrongOutputs (too many outputs). run() raises fname:Failed if the
 * computation fails. */
class MexArgs {
public:
    MexArgs(const char* fname, int nrhs, const mxArray* prhs[])
    : fname_(fname), nrhs_(nrhs), prhs_(prhs) {}

    int size() const { return nrhs_; }

    /* raises the error fname:id with the given printf-style message */
    void error(const char* id, const char* fmt, ...) const
    {
        char full_id[128], msg[512];
        std::snprintf(full_id, sizeof(full_id), "%s:%s", fname_, id);
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg, sizeof(msg), fmt, args);
        va_end(args);
        mexErrMsgIdAndTxt(full_id, "%s", msg);
    }

    /* checks the number of outputs and inputs */
    void check_counts(int nlhs, int nlhs_max, int nrhs_min, int nrhs_max) const
    {
        if (nlhs > nlhs_max)
            error("WrongOutputs", "Too many output arguments");
        if (nrhs_ < nrhs_min)
            error("WrongInputs", "Too few input arguments");
        if (nrhs_ > nrhs_max)
            error("WrongInputs", "Too many input arguments");
    }

    /* true if argument i is given and a string */
    bool is_string(int i) const { return i < nrhs_ && mxIsChar(prhs_[i]); }

    /* returns argument i, which needs to be a non-empty real numeric vector
     * with only finite elements */
    MexVector vector(int i, const char* name) const
    {
        const mxArray* a = as_double(prhs_[i]);
        if (!is_real_double(a) || mxGetNumberOfDimensions(a) != 2 ||
            (mxGetM(a) > 1 && mxGetN(a) > 1))
            error("WrongInput", "%s expected to be a real numeric vector", name);
        const size_t size = mxGetNumberOfElements(a);
        if (size == 0)
            error("WrongInput", "%s must not be empty", name);
        if (size > INT_MAX)
            error("WrongInput", "%s has too many elements", name);
        MexVector v;
        v.data = mxGetDoubles(a);
        v.size = static_cast<int>(size);
        for (int j = 0; j < v.size; ++j)
            if (!std::isfinite(v.data[j]))
                error("WrongInput", "%s must only contain finite values", name);
        return v;
    }

    /* returns argument i, which needs to be a finite real numeric scalar */
    double scalar(int i, const char* name) const
    {
        const mxArray* a = as_double(prhs_[i]);
        if (!is_real_double(a) || mxGetNumberOfElements(a) != 1)
            error("WrongInput", "%s expected to be a real numeric scalar", name);
        const double x = mxGetScalar(a);
        if (!std::isfinite(x))
            error("WrongInput", "%s needs to be finite", name);
        return x;
    }

    /* returns argument i, which needs to be an integer scalar of at least
     * min_value that fits into an int */
    int integer(int i, const char* name, int min_value = INT_MIN) const
    {
        const double x = scalar(i, name);
        if (x != std::floor(x) || x < min_value || x > INT_MAX)
            error("WrongInput", "%s needs to be an integer of at least %d and at most %d",
                  name, min_value, INT_MAX);
        return static_cast<int>(x);
    }

    /* returns argument i, the time step delta_t, which needs to be positive */
    double delta_t(int i) const
    {
        const double dt = scalar(i, "delta_t");
        if (!(dt > 0.0))
            error("WrongInput", "delta_t needs to be larger than 0");
        return dt;
    }

    /* returns the number of time steps of size delta_t, up to and including
     * t_max, given by argument i; at least one step is used */
    int steps(int i, double delta_t) const
    {
        const double t_max = scalar(i, "t_max");
        if (!(t_max > 0.0))
            error("WrongInput", "t_max needs to be larger than 0");
        const double n = std::ceil(t_max / delta_t);
        if (n > INT_MAX)
            error("WrongInput", "t_max / delta_t is too large");
        return std::max(static_cast<int>(n), 1);
    }

    /* checks that all elements of v are positive */
    void check_positive(const MexVector& v, const char* name) const
    {
        for (int j = 0; j < v.size; ++j)
            if (!(v.data[j] > 0.0))
                error("WrongInput", "%s needs to be positive", name);
    }

    /* checks that the bounds start below and above 0 */
    void check_bounds(const MexVector& b_lo, const MexVector& b_up) const
    {
        if (!(b_lo.data[0] < 0.0))
            error("WrongInput", "b_lo(1) needs to be negative");
        if (!(b_up.data[0] > 0.0))
            error("WrongInput", "b_up(1) needs to be positive");
    }

    /* returns the optional inverse leak time constant of argument i, which
     * needs to be non-negative; 0 if not given */
    double inv_leak(int i) const
    {
        if (i >= nrhs_) return 0.0;
        const double x = scalar(i, "inv_leak");
        if (x < 0.0)
            error("WrongInput", "inv_leak needs to be non-negative");
        return x;
    }

    /* processes the optional trailing arguments 'mnorm', 'yes' / 'no',
     * starting at argument i, and returns true if 'mnorm' is 'yes' */
    bool mnorm(int i) const
    {
        if (i >= nrhs_) return false;
        char str[6];
        if (!mxIsChar(prhs_[i]))
            error("WrongInput", "String argument expected but not found");
        if (mxGetString(prhs_[i], str, sizeof(str)) != 0 || std::strcmp(str, "mnorm") != 0)
            error("WrongInput", "\"mnorm\" string argument expected");
        if (i + 1 >= nrhs_ || !mxIsChar(prhs_[i + 1]))
            error("WrongInput", "String expected after \"mnorm\"");
        if (mxGetString(prhs_[i + 1], str, sizeof(str)) != 0 ||
            (std::strcmp(str, "yes") != 0 && std::strcmp(str, "no") != 0))
            error("WrongInput", "\"yes\" or \"no\" expected after \"mnorm\"");
        if (i + 2 < nrhs_)
            error("WrongInputs", "Too many input arguments");
        return std::strcmp(str, "yes") == 0;
    }

    /* Runs f(), and raises the error fname:Failed if f() throws a C++
     * exception. As MATLAB errors might not call destructors, f() must not
     * raise MATLAB errors, and the error is raised only after all objects
     * created by f() have been destroyed. */
    template <typename F>
    void run(F f) const
    {
        char msg[256] = "";
        bool failed = true;
        try {
            f();
            failed = false;
        } catch (const std::bad_alloc&) {
            std::snprintf(msg, sizeof(msg), "out of memory");
        } catch (const std::exception& e) {
            std::snprintf(msg, sizeof(msg), "%s", e.what());
        } catch (...) {
            std::snprintf(msg, sizeof(msg), "unknown error");
        }
        if (failed)
            error("Failed", "Computation failed: %s", msg);
    }

private:
    static bool is_real_double(const mxArray* a)
    {
        return mxIsDouble(a) && !mxIsComplex(a) && !mxIsSparse(a);
    }

    /* returns a, converted to double if it is of another numeric type. The
     * converted array is temporary, and freed when the MEX function returns
     * or raises an error. */
    static const mxArray* as_double(const mxArray* a)
    {
        if (mxIsDouble(a) || !mxIsNumeric(a)) return a;
        mxArray* in = const_cast<mxArray*>(a);
        mxArray* out = nullptr;
        if (mexCallMATLAB(1, &out, 1, &in, "double") != 0 || out == nullptr)
            return a;
        return out;
    }

    const char* fname_;
    int nrhs_;
    const mxArray** prhs_;
};


/* returns the arrays a and b as the nlhs outputs plhs, where plhs has space
 * for at least one output even if nlhs is 0 */
inline void mex_set_outputs(int nlhs, mxArray* plhs[], mxArray* a, mxArray* b)
{
    plhs[0] = a;
    if (nlhs >= 2) plhs[1] = b;
    else mxDestroyArray(b);
}


/* Computes the first-passage time densities of the model returned by
 * create_dm() in n steps into new 1 x n arrays g1 and g2, normalised if
 * mnorm is true, and returns them as the nlhs outputs plhs. */
template <typename F>
void mex_compute_pdf(const MexArgs& args, F create_dm, int n, bool mnorm,
                     int nlhs, mxArray* plhs[])
{
    mxArray* g1_array = mxCreateDoubleMatrix(1, n, mxREAL);
    mxArray* g2_array = mxCreateDoubleMatrix(1, n, mxREAL);
    double* g1 = mxGetDoubles(g1_array);
    double* g2 = mxGetDoubles(g2_array);
    args.run([&] {
        std::unique_ptr<DMBase> dm(create_dm());
        ExtArray g1_ext(ExtArray::shared_noowner(g1), n);
        ExtArray g2_ext(ExtArray::shared_noowner(g2), n);
        dm->pdfseq(n, g1_ext, g2_ext);
        if (mnorm) dm->mnorm(g1_ext, g2_ext);
    });
    mex_set_outputs(nlhs, plhs, g1_array, g2_array);
}


/* Draws n first-passage times and bounds (true = upper) from the model
 * returned by create_dm() into new 1 x n arrays t and b, with a random seed
 * if seed is 0, and returns them as the nlhs outputs plhs. */
template <typename F>
void mex_draw_samples(const MexArgs& args, F create_dm, int n, int seed,
                      int nlhs, mxArray* plhs[])
{
    mxArray* t_array = mxCreateDoubleMatrix(1, n, mxREAL);
    mxArray* b_array = mxCreateLogicalMatrix(1, n);
    double* t = mxGetDoubles(t_array);
    mxLogical* b = mxGetLogicals(b_array);
    args.run([&] {
        std::unique_ptr<DMBase> dm(create_dm());
        DMBase::rngeng_t rngeng;
        if (seed == 0) {
            /* std::random_device is deterministic for some compilers, such
             * as MinGW-w64 before GCC 9.2, and is thus mixed with the time */
            const auto now = std::chrono::high_resolution_clock::now();
            const unsigned long long ticks = now.time_since_epoch().count();
            std::seed_seq seq{std::random_device()(),
                              static_cast<unsigned>(ticks),
                              static_cast<unsigned>(ticks >> 32)};
            rngeng.seed(seq);
        } else
            rngeng.seed(seed);
        for (int i = 0; i < n; ++i) {
            const DMSample s = dm->rand(rngeng);
            t[i] = s.t();
            b[i] = s.upper_bound();
        }
    });
    mex_set_outputs(nlhs, plhs, t_array, b_array);
}

#endif  // MEX_HELPER_H
