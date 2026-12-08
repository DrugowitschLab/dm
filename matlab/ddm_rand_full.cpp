/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_full.cpp - draws first-passage times and bounds from diffusion models
 *                     with asymmetric bounds, time-varying diffusion variance,
 *                     and optional leaky integration.
 *
 * See ddm_rand_full.m for usage information, and README.md for how to compile it.
 */

#include "mex_helper.h"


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
    const double delta_t = args.delta_t(4);
    const int n = args.integer(5, "n", 1);
    const double inv_leak = args.inv_leak(6);
    const int seed = args.size() > 7 ? args.integer(7, "seed") : 0;
    args.check_positive(sig2, "sig2");
    args.check_bounds(b_lo, b_up);

    /* draw samples */
    mex_draw_samples(args, [&] {
        const ExtArray zero = ExtArray::const_array(0.0);
        return inv_leak != 0.0 ?
            DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                           zero, zero, delta_t, inv_leak) :
            DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                           zero, zero, delta_t);
    }, n, seed, nlhs, plhs);
}
