function [g1, g2] = ddm_fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, ...
                                  b_up_deriv, delta_t, t_max, varargin)
% computes first-passage time densities of general diffusion models
%
% [g1, g2] = ddm_fpt_full(mu, sig2, b_lo, b_up, b_lo_deriv, b_up_deriv, ...
%                         delta_t, t_max[, inv_leak])
%
% computes the first-passage time densities of the diffusion model
%
% dx / dt = - inv_leak x(t) + mu(t) + sqrt(sig2(t)) eta(t),
%
% with x(0) = 0, where eta is zero-mean unit-variance white noise, and the
% lower and upper bound at b_lo(t) and b_up(t), with b_lo(1) < 0 < b_up(1).
% mu and sig2 > 0 are the drift and diffusion variance over time in steps of
% delta_t, and b_lo_deriv and b_up_deriv are the time derivatives of the
% bounds. g1 and g2 are 1 x n vectors with the probability densities of
% hitting the upper and lower bound, respectively, at times delta_t,
% 2 delta_t, ..., n delta_t, where n = max(1, ceil(t_max / delta_t)).
%
% Vector arguments are row or column vectors in steps of delta_t, starting at
% time 0. If they are shorter than required, their last element is repeated,
% such that scalars specify constant parameters. Only b_lo_deriv and
% b_up_deriv are instead assumed to be 0 beyond their length. All arguments
% can be of any real numeric type, and must only contain finite values.
%
% The optional inv_leak >= 0 is the inverse time constant of leaky
% integration, and defaults to 0. If inv_leak = 0, a different algorithm is
% used than for inv_leak > 0.
%
% The densities are found by solving an integral equation, as described in
% Smith (2000) "Stochastic Dynamic Models of Response Time and Accuracy: A
% Foundational Primer", J Math Psych 44, 408-463.
%
% [g1, g2] = ddm_fpt_full(..., 'mnorm', 'yes')
%
% normalises g1 and g2 such that the densities integrate to 1. To do so,
% negative densities, which can result from numerical errors, are set to 0.
% Then, any missing mass, e.g., due to first-passage times beyond t_max, is
% added to the last elements of g1 and g2, and any excess mass is removed by
% scaling g1 and g2, such that the proportion of the mass in g1 and g2 remains
% unchanged. If g1 and g2 contain no mass, this proportion is undefined, and
% the mass is split equally between them. By default, 'mnorm' is 'no'.
%
% Copyright (c) 2013, 2014 Jan Drugowitsch
% All rights reserved.
% See the file LICENSE for licensing information.

error('Not implemented as M-file; compile the MEX file with build_mex');
