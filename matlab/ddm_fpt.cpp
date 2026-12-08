/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_fpt.cpp - computes first-passage time densities of diffusion models with
 *               symmetric bounds, optionally with weighted accumulation.
 *
 * See ddm_fpt.m for usage information, and README.md for how to compile it.
 */

#include "mex_helper.h"


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [g1, g2] = ddm_fpt(mu, bound, delta_t, t_max[, k][, 'mnorm', 'yes'/'no']) */
    const MexArgs args("ddm_fpt", nrhs, prhs);
    args.check_counts(nlhs, 2, 4, 7);
    const MexVector mu = args.vector(0, "mu");
    const MexVector bound = args.vector(1, "bound");
    const double delta_t = args.delta_t(2);
    const int n = args.steps(3, delta_t);
    if (!(bound.data[0] > 0.0))
        args.error("WrongInput", "bound(1) needs to be positive");
    /* weighted accumulation if a non-string fifth argument k is given */
    const bool weighted = args.size() > 4 && !args.is_string(4);
    const double k = weighted ? args.scalar(4, "k") : 0.0;
    if (weighted && mu.data[0] == 0.0)
        args.error("WrongInput", "a(1) must not be 0");
    const bool mnorm = args.mnorm(weighted ? 5 : 4);

    /* compute densities */
    mex_compute_pdf(args, [&] {
        return weighted ? DMBase::createw(mu.ext(), bound.ext(), k, delta_t) :
                          DMBase::create(mu.ext(), bound.ext(), delta_t);
    }, n, mnorm, nlhs, plhs);
}
