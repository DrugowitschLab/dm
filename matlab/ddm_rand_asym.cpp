/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_asym.cpp - draw first-passage time samples and boundaries from
 *                     adiffusion model with asymmetric boundaries.
 *
 * [t, b] = ddm_rand_sym(mu, b_lo, b_up, delta_t, n[, seed])
 *
 * mu, b_lo, and b_up are vectors of drift rates and lower and upper bound
 * heights over time, in steps of delta_t. n is the number of samples to draw.
 * If seed is given at not 0, it is used as the seed for the random number
 * generator.
 *
 * The assumed model is
 *
 * dx / dt = mu(t) + eta(t)
 *
 * where eta is zero-mean unit variance white noise. The bounds are at b_lo
 * and b_up.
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
    /* [t, b] = ddm_rand_asym(mu, b_lo, b_up, delta_t, n[, seed]) */
    const MexArgs args("ddm_rand_asym", nrhs, prhs);
    args.check_counts(nlhs, 2, 5, 6);
    const MexVector mu = args.vector(0, "mu");
    const MexVector b_lo = args.vector(1, "b_lo");
    const MexVector b_up = args.vector(2, "b_up");
    const double delta_t = args.scalar(3, "delta_t");
    const int n = args.integer(4, "n");
    const int seed = args.size() > 5 ? args.integer(5, "seed") : 0;
    if (delta_t <= 0.0)
        args.error("WrongInput", "delta_t needs to be larger than 0");
    if (n <= 0)
        args.error("WrongInput", "n needs to be larger than 0");

    /* draw samples */
    DMBase* dm = DMBase::create(mu.ext(), ExtArray::const_array(1.0),
                                b_lo.ext(), b_up.ext(),
                                ExtArray::const_array(0.0), ExtArray::const_array(0.0),
                                delta_t);
    mex_draw_samples(*dm, n, seed, plhs[0], plhs[1]);
    delete dm;
}
