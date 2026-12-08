/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_fpt_full.cpp - computing the DDM first-passage time distribution as described
 *                    in Smith (2000) "Stochastic Dynamic Models of Response Time
 *                    and Accurary: A Foundational Primer" and other sources. Drift
 *                    rate, bounds, and diffusion variance is allowed to vary over
 *                    time.
 *
 * [g1, g2] = ddm_fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv,
 *                         delta_t, t_max, [inv_leak])
 *
 * mu, ..., b_up_deriv are all vectors in steps of delta_t. mu and sig2 are the
 * drift rate and variance, respectively. b_lo and b_up are the location of the
 * lower and upper bound, and b_lo_deriv and b_up_deriv are their time
 * derivatives. t_max is the maximum time up until which the first-passage time
 * distributions are evaluated. g1 and g2 hold the probability densities of
 * hitting the upper and lower bound, respectively, in steps of delta_t up to
 * and including t_max. If the given vectors are shorter than t_max, their last
 * element is replicated (except for b_lo_deriv / b_up_deriv, whose last element
 * is set to 0).
 * 
 * If inv_leak is given, a leaky integator rather than a non-leaky one is
 * assumed. In this case, inv_leak is 1 / leak time constant. The non-leaky
 * case is the same as inv_leak = 0, but uses a different algorithm to compute
 * the probability densities.
 *
 * The assumed model is
 *
 * dx / dt = - inv_leak * x(t) + mu(t) + sqrt(sig2(t)) eta(t)
 *
 * where eta is zero-mean unit variance white noise. The bound is on x.
 * inv_leak defaults to 0 if not given.
 *
 * [g1, g2] = ddm_fpt_full(..., 'mnorm', 'yes')
 *
 * Causes both g1 and g2 to be normalised such that the densities integrate to
 * 1. The normalisation is performed by adding all missing mass to the last
 * element of g1 / g2, such that the proportion of the mass in g1 and g2
 * remains unchanged. This is useful if there is some significant portion of
 * the mass expected to occur after t_max. By default, 'mnorm' is set to 'no'. 
 *
 * 2012-02-28 Jan Drugowitsch   initial release v0.1
 */

#include "mex_helper.h"

#include <cmath>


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
    const double delta_t = args.scalar(6, "delta_t");
    const double t_max = args.scalar(7, "t_max");
    if (delta_t <= 0.0)
        args.error("WrongInput", "delta_t needs to be larger than 0");
    if (t_max <= delta_t)
        args.error("WrongInput", "t_max needs to be larger than delta_t");
    /* leaky integration if a non-string ninth argument inv_leak is given */
    const bool has_inv_leak = args.size() > 8 && !args.is_string(8);
    const double inv_leak = has_inv_leak ? args.scalar(8, "inv_leak") : 0.0;
    if (inv_leak < 0.0)
        args.error("WrongInput", "inv_leak needs to be non-negative");
    const bool mnorm = args.mnorm(has_inv_leak ? 9 : 8);

    /* compute densities; bound derivatives are 0 beyond the given vectors */
    const int n = static_cast<int>(std::ceil(t_max / delta_t));
    DMBase* dm = inv_leak != 0.0 ?
        DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                       b_lo_deriv.ext(0.0), b_up_deriv.ext(0.0), delta_t, inv_leak) :
        DMBase::create(mu.ext(), sig2.ext(), b_lo.ext(), b_up.ext(),
                       b_lo_deriv.ext(0.0), b_up_deriv.ext(0.0), delta_t);
    mex_compute_pdf(*dm, n, mnorm, plhs[0], plhs[1]);
    delete dm;
}
