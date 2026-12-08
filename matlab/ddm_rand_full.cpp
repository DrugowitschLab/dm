/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_full.cpp - draw first-passage time samples and boundaries from
 *                     a diffusion model in which drift rate, bounds, and
 *                     diffusion variance are allowed to vary over time.
 *
 * [t, b] = ddm_rand_full(mu, sig2, b_lo, b_up, delta_t, n[, inv_leak[, seed]])
 *
 * mu, ..., b_up are all vectors in steps of delta_t. mu and sig2 are the
 * drift rate and variance, respectively. b_lo and b_up are the location of the
 * lower and upper bound. delta_t is the simulation step size. n is the number
 * of samples to draw.
 *
 * If inv_leak is given, a leaky integator rather than a non-leaky one is
 * assumed. In this case, inv_leak is 1 / leak time constant. The non-leaky
 * case is the same as inv_leak = 0.
 *
 * If seed is given at not 0, it is used as the seed for the random number
 * generator.
 *
 * The assumed model is
 *
 * dx / dt = - inv_leak * x(t) + mu(t) + sqrt(sig2(t)) eta(t)
 *
 * where eta is zero-mean unit variance white noise. The bound is on x.
 * 
 * The returned t and b are a vector of first-passage times, and booleans about
 * which bound (true = upper) was hit. Both vectors are of size n.
 *
 * Unless drift, variance and bounds are constant, the method uses the
 * Euler-Maruyama method to simulate the diffusion model.
 */

#include "mex_helper.h"

#include <cmath>


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [t, b] = ddm_rand_full(mu, sig2, b_lo, b_up, delta_t, n[, inv_leak[, seed]]) */
    const MexArgs args("ddm_rand_full", nrhs, prhs);
    args.check_counts(nlhs, 2, 6, 8);
    const MexVector mu = args.vector(0, "mu");
    const MexVector sig2 = args.vector(1, "sig2");
    const MexVector b_lo = args.vector(2, "b_lo");
    const MexVector b_up = args.vector(3, "b_up");
    const double delta_t = args.scalar(4, "delta_t");
    const int n = args.integer(5, "n");
    const double inv_leak = args.size() > 6 ? args.scalar(6, "inv_leak") : 0.0;
    const int seed = args.size() > 7 ? args.integer(7, "seed") : 0;
    if (delta_t <= 0.0)
        args.error("WrongInput", "delta_t needs to be larger than 0");
    if (n <= 0)
        args.error("WrongInput", "n needs to be larger than 0");
    if (inv_leak < 0.0)
        args.error("WrongInput", "inv_leak needs to be non-negative");

    /* draw samples */
    const ExtArray zero = ExtArray::const_array(0.0);
    DMBase* dm = inv_leak != 0.0 ?
        DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                       zero, zero, delta_t, inv_leak) :
        DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                       zero, zero, delta_t);
    mex_draw_samples(*dm, n, seed, plhs[0], plhs[1]);
    delete dm;
}
