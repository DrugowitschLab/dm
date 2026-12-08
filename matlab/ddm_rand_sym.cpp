/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_rand_sym.cpp - draws first-passage times and bounds from diffusion models
 *                    with symmetric bounds.
 *
 * See ddm_rand_sym.m for usage information, and README.md for how to compile it.
 */

#include "mex_helper.h"


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [t, b] = ddm_rand_sym(mu, bound, delta_t, n[, seed]) */
    const MexArgs args("ddm_rand_sym", nrhs, prhs);
    args.check_counts(nlhs, 2, 4, 5);
    const MexVector mu = args.vector(0, "mu");
    const MexVector bound = args.vector(1, "bound");
    const double delta_t = args.delta_t(2);
    const int n = args.integer(3, "n", 1);
    const int seed = args.size() > 4 ? args.integer(4, "seed") : 0;
    if (!(bound.data[0] > 0.0))
        args.error("WrongInput", "bound(1) needs to be positive");

    /* draw samples */
    mex_draw_samples(args, [&] {
        return DMBase::create(mu.ext(), bound.ext(), delta_t);
    }, n, seed, nlhs, plhs);
}
