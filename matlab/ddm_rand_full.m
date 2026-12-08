function [t, b] = ddm_rand_full(mu, sig2, b_lo, b_up, delta_t, n, inv_leak, ...
                                seed)
% draws first-passage times and bounds of general diffusion models
%
% [t, b] = ddm_rand_full(mu, sig2, b_lo, b_up, delta_t, n[, inv_leak[, seed]])
%
% draws n samples of first-passage times and bounds from the diffusion model
%
% dx / dt = - inv_leak x(t) + mu(t) + sqrt(sig2(t)) eta(t),
%
% with x(0) = 0, where eta is zero-mean unit-variance white noise, and the
% lower and upper bound at b_lo(t) and b_up(t), with b_lo(1) < 0 < b_up(1).
% mu, sig2 > 0, b_lo and b_up are the drift, diffusion variance, and bounds
% over time in steps of delta_t. The optional inv_leak >= 0 is the inverse
% time constant of leaky integration, and defaults to 0.
%
% Vector arguments are row or column vectors in steps of delta_t, starting at
% time 0. If they are shorter than required, their last element is repeated,
% such that scalars specify constant parameters. All arguments can be of any
% real numeric type, and must only contain finite values.
%
% The returned t and b are 1 x n vectors of first-passage times, and logicals
% that are true if the upper bound was hit. If seed is given and not 0, it
% is used as the seed for the random number generator, and a random seed is
% used otherwise. seed needs to be an integer between -2^31 and 2^31 - 1.
%
% Unless stated otherwise, samples are drawn by simulating trajectories in
% steps of delta_t, using the Euler-Maruyama method. As these trajectories
% only detect bound crossings at multiples of delta_t, they overshoot the
% bounds, which biases first-passage times upwards by O(sqrt(delta_t)). If mu,
% b_lo and b_up are constant (i.e., scalars), sig2 = 1, and inv_leak = 0,
% samples are instead drawn exactly by the much faster method described in
% Drugowitsch (2016) "Fast and accurate Monte Carlo sampling of first-passage
% times from Wiener diffusion models", Sci Rep 6, 20490.
%
% Sampling continues until a bound is reached. Thus, it can take very long for
% models that rarely reach the bounds, and cannot be interrupted.
%
% Copyright (c) 2016 Jan Drugowitsch
% All rights reserved.
% See the file LICENSE for licensing information.

error('Not implemented as M-file; compile the MEX file with build_mex');
