/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_sym.cpp - draw first-passage time samples and boundaries from
 *                    diffusion model with symmetric boundaries.
 *
 * [t, b] = ddm_rand_sym(mu, bound, delta_t, n[, seed])
 *
 * mu and bound are vectors of drift rates and bound height over time, in steps
 * of delta_t. n is the number of samples to draw. If seed is given at not 0,
 * it is used as the seed for the random number generator.
 *
 * The assumed model is
 *
 * dx / dt = mu(t) + eta(t)
 *
 * where eta is zero-mean unit variance white noise. The bound is on x and -x.
 *
 * The returned t and b are a vector of first-passage times, and booleans about
 * which bound (true = upper) was hit. Both vectors are of size n.
 *
 * The method uses more efficient methods of computing the first-passage time
 * density if either mu is constant (i.e. given as a scalar) or both mu and
 * the bound are constant.
 */

#include "mex_helper.h"

#include <cmath>


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [t, b] = ddm_rand_sym(mu, bound, delta_t, n[, seed]) */
    const MexArgs args("ddm_rand_sym", nrhs, prhs);
    args.check_counts(nlhs, 2, 4, 5);
    const MexVector mu = args.vector(0, "mu");
    const MexVector bound = args.vector(1, "bound");
    const double delta_t = args.scalar(2, "delta_t");
    const int n = args.integer(3, "n");
    const int seed = args.size() > 4 ? args.integer(4, "seed") : 0;
    if (delta_t <= 0.0)
        args.error("WrongInput", "delta_t needs to be larger than 0");
    if (n <= 0)
        args.error("WrongInput", "n needs to be larger than 0");

    /* draw samples */
    DMBase* dm = DMBase::create(mu.ext(), bound.ext(), delta_t);
    mex_draw_samples(*dm, n, seed, plhs[0], plhs[1]);
    delete dm;
}
