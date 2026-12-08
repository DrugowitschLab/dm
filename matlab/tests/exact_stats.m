function [p_up, t_mean] = exact_stats(mu, b_lo, b_up, sig2)
% returns exact P(upper bound) and mean first-passage time
%
% [p_up, t_mean] = exact_stats(mu, b_lo, b_up[, sig2])
%
% for a diffusion model with constant, non-zero drift mu, constant bounds
% b_lo < 0 < b_up, and constant diffusion variance sig2 (default 1).

if nargin < 4
    sig2 = 1;
end
a = 2 * mu / sig2;
p_up = expm1(-a * b_lo) / (exp(-a * b_lo) - exp(-a * b_up));
t_mean = (p_up * b_up + (1 - p_up) * b_lo) / mu;
