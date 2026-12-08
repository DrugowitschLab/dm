function [g1, g2] = ddm_fpt(mu, bound, delta_t, t_max, varargin)
% computes first-passage time densities for symmetric bounds
%
% [g1, g2] = ddm_fpt(mu, bound, delta_t, t_max)
%
% computes the first-passage time densities of the diffusion model
%
% dx / dt = mu(t) + eta(t),
%
% with x(0) = 0, where eta is zero-mean unit-variance white noise, and bounds
% at -bound(t) and bound(t), with bound(1) > 0. mu and bound are the drift and
% bound over time in steps of delta_t. g1 and g2 are 1 x n vectors with the
% probability densities of hitting the upper and lower bound, respectively, at
% times delta_t, 2 delta_t, ..., n delta_t, where n = max(1, ceil(t_max /
% delta_t)).
%
% Vector arguments are row or column vectors in steps of delta_t, starting at
% time 0. If they are shorter than required, their last element is repeated,
% such that scalars specify constant parameters. All arguments can be of any
% real numeric type, and must only contain finite values.
%
% The densities are found by solving an integral equation, as described in
% Smith (2000) "Stochastic Dynamic Models of Response Time and Accuracy: A
% Foundational Primer", J Math Psych 44, 408-463. More efficient methods are
% used if mu, or both mu and bound, are constant (i.e., scalars).
%
% [g1, g2] = ddm_fpt(a, bound, delta_t, t_max, k)
%
% computes the first-passage time densities for weighted accumulation, with
% weights a(t), which can be 0 at some or all times, and the scalar
% proportionality constant k, assuming the model
%
% dz / dt = k a(t) + eta(t),
% dx / dt = a(t) dz / dt.
%
% [g1, g2] = ddm_fpt(..., 'mnorm', 'yes')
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
