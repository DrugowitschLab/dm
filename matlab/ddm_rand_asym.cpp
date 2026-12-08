/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_asym.cpp - draws first-passage times and bounds from diffusion models
 *                     with asymmetric bounds.
 *
 * See ddm_rand_asym.m for usage information, and README.md for how to compile it.
 */

#include "mex_helper.h"


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [t, b] = ddm_rand_asym(mu, b_lo, b_up, delta_t, n[, seed]) */
    const MexArgs args("ddm_rand_asym", nrhs, prhs);
    args.check_counts(nlhs, 2, 5, 6);
    const MexVector mu = args.vector(0, "mu");
    const MexVector b_lo = args.vector(1, "b_lo");
    const MexVector b_up = args.vector(2, "b_up");
    const double delta_t = args.delta_t(3);
    const int n = args.integer(4, "n", 1);
    const int seed = args.size() > 5 ? args.integer(5, "seed") : 0;
    args.check_bounds(b_lo, b_up);

    /* draw samples */
    mex_draw_samples(args, [&] {
        return DMBase::create(mu.ext(), ExtArray::const_array(1.0),
                              b_lo.ext(), b_up.ext(),
                              ExtArray::const_array(0.0), ExtArray::const_array(0.0),
                              delta_t);
    }, n, seed, nlhs, plhs);
}
