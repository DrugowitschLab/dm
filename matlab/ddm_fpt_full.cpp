/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_fpt_full.cpp - computes first-passage time densities of diffusion models
 *                    with asymmetric bounds, time-varying diffusion variance,
 *                    and optional leaky integration.
 *
 * See ddm_fpt_full.m for usage information, and README.md for how to compile it.
 */

#include "mex_helper.h"


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [g1, g2] = ddm_fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv,
                               delta_t, t_max[, inv_leak][, 'mnorm', 'yes'/'no']) */
    const MexArgs args("ddm_fpt_full", nrhs, prhs);
    args.check_counts(nlhs, 2, 8, 11);
    const MexVector mu = args.vector(0, "mu");
    const MexVector sig2 = args.vector(1, "sig2");
    const MexVector b_lo = args.vector(2, "b_lo");
    const MexVector b_up = args.vector(3, "b_up");
    const MexVector b_lo_deriv = args.vector(4, "b_lo_deriv");
    const MexVector b_up_deriv = args.vector(5, "b_up_deriv");
    const double delta_t = args.delta_t(6);
    const int n = args.steps(7, delta_t);
    args.check_positive(sig2, "sig2");
    args.check_bounds(b_lo, b_up);
    /* leaky integration if a non-string ninth argument inv_leak is given */
    const bool has_inv_leak = args.size() > 8 && !args.is_string(8);
    const double inv_leak = has_inv_leak ? args.inv_leak(8) : 0.0;
    const bool mnorm = args.mnorm(has_inv_leak ? 9 : 8);

    /* compute densities; bound derivatives are 0 beyond the given vectors */
    mex_compute_pdf(args, [&] {
        return inv_leak != 0.0 ?
            DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                           b_lo_deriv.ext(0.0), b_up_deriv.ext(0.0), delta_t, inv_leak) :
            DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                           b_lo_deriv.ext(0.0), b_up_deriv.ext(0.0), delta_t);
    }, n, mnorm, nlhs, plhs);
}
