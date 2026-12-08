function [p_up, t_mean, mass] = fpt_stats(g1, g2, delta_t)
% returns P(upper bound), mean first-passage time, and total probability mass
%
% [p_up, t_mean, mass] = fpt_stats(g1, g2, delta_t)
%
% g1 and g2 are the first-passage time densities at the upper and lower bound,
% in steps of delta_t, starting at delta_t. p_up and t_mean are normalised by
% the total mass.

t = (1:numel(g1)) * delta_t;
mass = (sum(g1) + sum(g2)) * delta_t;
p_up = sum(g1) * delta_t / mass;
t_mean = sum(t(:) .* (g1(:) + g2(:))) * delta_t / mass;
