/**
 * Copyright (c) 2013, 2014 Jan Drugowitsch
 * All rights reserved.
 * See the file LICENSE for licensing information.
 *
 * ddm_fpt.cpp - comuting the DDM first-passage time distribution as described in
 *               Smith (2000) "Stochastic Dynamic Models of Response Time and 
 *               Accurary: A Foundational Primer" and other sources. Both the
 *               drift rate and the (symmetric) bound can vary over time.
 *               A variant for weighted accumulation is also provided.
 *
 * [g1, g2] = ddm_fpt(mu, bound, delta_t, t_max, ...)
 *
 * mu and bound are vectors of drift rates and bound height over time, in steps
 * of delta_t. t_max is the maximum time up until which the first-passage time
 * distributions are evaluated. g1 and g2 hold the probability densities of
 * hitting the upper bound and lower bound, respectively, in steps of delta_t
 * up to and including t_max. If the vectors mu and bound are shorter than
 * t_max, their last elements replicated.
 *
 * The assumed model is
 *
 * dx / dt = mu(t) + eta(t)
 *
 * where eta is zero-mean unit variance white noise. The bound is on x and -x.
 *
 * The method uses more efficient methods of computing the first-passage time
 * density if either mu is constant (i.e. given as a scalar) or both mu and
 * the bound are constant.
 *
 *
 * [g1, g2] = ddm_fpt(a, bound, delta_t, t_max, k, ...)
 *
 * Performs weighted accumulation with weights given by vector a. k is a scalar
 * that determines the proportionality constant. The assumed model is
 *
 * dz / dt = k a(t) + eta(t)
 * dx / dt = a(t) dz / dt
 *
 * The bound is on x and -x.
 *
 * [g1, g2] = ddm_fpt(..., 'mnorm', 'yes')
 *
 * Causes both g1 and g2 to be normalised such that the densities integrate to
 * 1. The normalisation is performed by adding all missing mass to the last
 * element of g1 / g2, such that the proportion of the mass in g1 and g2
 * remains unchanged. This is useful if there is some significant portion of
 * the mass expected to occur after t_max. By default, 'mnorm' is set to 'no'. 
 */

#include "mex_helper.h"

#include <cmath>


/** the gateway function */
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    /* [g1, g2] = ddm_fpt(mu, bound, delta_t, t_max[, k][, 'mnorm', 'yes'/'no']) */
    const MexArgs args("ddm_fpt", nrhs, prhs);
    args.check_counts(nlhs, 2, 4, 7);
    const MexVector mu = args.vector(0, "mu");
    const MexVector bound = args.vector(1, "bound");
    const double delta_t = args.scalar(2, "delta_t");
    const double t_max = args.scalar(3, "t_max");
    if (delta_t <= 0.0)
        args.error("WrongInput", "delta_t needs to be larger than 0");
    if (t_max <= delta_t)
        args.error("WrongInput", "t_max needs to be larger than delta_t");
    /* weighted accumulation if a non-string fifth argument k is given */
    const bool weighted = args.size() > 4 && !args.is_string(4);
    const double k = weighted ? args.scalar(4, "k") : 0.0;
    const bool mnorm = args.mnorm(weighted ? 5 : 4);

    /* compute densities */
    const int n = static_cast<int>(std::ceil(t_max / delta_t));
    DMBase* dm = weighted ? DMBase::createw(mu.ext(), bound.ext(), k, delta_t) :
                            DMBase::create(mu.ext(), bound.ext(), delta_t);
    mex_compute_pdf(*dm, n, mnorm, plhs[0], plhs[1]);
    delete dm;
}
