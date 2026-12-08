% script demonstrating the use of the MEX functions
%
% Plots the first-passage time densities of various diffusion models, computed
% by ddm_fpt and ddm_fpt_full, and compares statistics of samples drawn by
% ddm_rand_sym, ddm_rand_asym and ddm_rand_full with exact values. The MEX
% functions need to be compiled before running this script (see README.md).
%
% Copyright (c) 2013, 2014 Jan Drugowitsch
% All rights reserved.
% See the file LICENSE for licensing information.


%% first-passage time densities
% time discretisation, maximum time
delta_t = 1e-3;
t_max = 2.5;
% times of densities, starting at delta_t
ts = (1:ceil(t_max / delta_t)) * delta_t;
% times of time-varying parameters, starting at 0
t_par = ts - delta_t;

figure;
hold on;
% densities at the upper bound are plotted upwards, those at the lower bound
% downwards
h = zeros(1, 6);

% constant bound, constant drift
% same as [g1, g2] = ddm_fpt_full(1, 1, -1, 1, 0, 0, delta_t, t_max);
[g1, g2] = ddm_fpt(1, 1, delta_t, t_max);
h(1) = plot(ts, g1, 'k-', 'LineWidth', 1);
plot(ts, -g2, 'k-', 'LineWidth', 1);

% linear time-varying bound, constant drift
bound = 1 - 0.25 * t_par;
% same as (up to discretisation errors), with derivatives 0.25 and -0.25 of
% the lower and upper bound,
% [g1, g2] = ddm_fpt_full(1, 1, -bound, bound, 0.25 * ones(size(bound)), ...
%                         -0.25 * ones(size(bound)), delta_t, t_max);
[g1, g2] = ddm_fpt(1, bound, delta_t, t_max);
h(2) = plot(ts, g1, 'b-', 'LineWidth', 1);
plot(ts, -g2, 'b-', 'LineWidth', 1);

% constant bound, time-varying drift
mu = 1 + 0.5 * t_par;
% same as [g1, g2] = ddm_fpt_full(mu, 1, -1, 1, 0, 0, delta_t, t_max);
[g1, g2] = ddm_fpt(mu, 1, delta_t, t_max);
h(3) = plot(ts, g1, 'r-', 'LineWidth', 1);
plot(ts, -g2, 'r-', 'LineWidth', 1);

% time-varying bound, time-varying drift
% same as [g1, g2] = ddm_fpt_full(mu, 1, -bound, bound, ...
%                                 0.25 * ones(size(bound)), ...
%                                 -0.25 * ones(size(bound)), delta_t, t_max);
[g1, g2] = ddm_fpt(mu, bound, delta_t, t_max);
h(4) = plot(ts, g1, 'g-', 'LineWidth', 1);
plot(ts, -g2, 'g-', 'LineWidth', 1);

% constant bound, constant drift, leaky integration
% we need to use ddm_fpt_full, as ddm_fpt does not support leaky integration
[g1, g2] = ddm_fpt_full(1, 1, -1, 1, 0, 0, delta_t, t_max, 0.5);
h(5) = plot(ts, g1, 'b--', 'LineWidth', 1);
plot(ts, -g2, 'b--', 'LineWidth', 1);

% constant bound, weighted integration with weights a and k = 1, which
% corresponds to drift k a^2 and diffusion variance a^2
a = 0.6 + 0.4 * cos(t_par * 2 * pi);
% same as [g1, g2] = ddm_fpt_full(a.^2, a.^2, -1, 1, 0, 0, delta_t, t_max);
[g1, g2] = ddm_fpt(a, 1, delta_t, t_max, 1);
h(6) = plot(ts, g1, 'r--', 'LineWidth', 1);
plot(ts, -g2, 'r--', 'LineWidth', 1);

% complete plot
plot([0, t_max], [0 0], 'k:');
xlabel('t');
ylabel('g_u(t) (upwards), g_l(t) (downwards)');
set(gca, 'TickDir', 'out');
% leave space for the legend
ylim([-0.5, 2.2]);
legend(h, {'constant', 'collapsing bound', 'increasing drift', ...
           'collapsing bound, increasing drift', 'leaky', 'weighted'});


%% normalising densities
% densities until t_max miss the probability mass of later first-passage
% times, which 'mnorm' adds to their last elements
[g1, g2] = ddm_fpt(0.5, 1.5, delta_t, 1);
[h1, h2] = ddm_fpt(0.5, 1.5, delta_t, 1, 'mnorm', 'yes');
fprintf('Probability mass of densities until t = 1: %6.4f, with mnorm: %6.4f\n\n', ...
        (sum(g1) + sum(g2)) * delta_t, (sum(h1) + sum(h2)) * delta_t);


%% sampling
% constant drift and bounds, n samples, random number generator seed
mu = 1;
bound = 1;
b_lo = -1.5;
n = 10000;
seed = 1234;

% exact P(upper bound) and mean first-passage times
p_sym = 1 / (1 + exp(-2 * mu * bound));
t_sym = bound / mu * tanh(mu * bound);
p_asym = expm1(-2 * mu * b_lo) / (exp(-2 * mu * b_lo) - exp(-2 * mu * bound));
t_asym = (p_asym * bound + (1 - p_asym) * b_lo) / mu;

fprintf('Drift %g, bounds at +/-%g, or at %g and %g, %d samples\n', ...
        mu, bound, b_lo, bound, n);
fprintf('  %-40s P(upper)  <T>\n', '');
fprintf('  %-40s %6.4f    %6.4f\n', 'exact, symmetric bounds', p_sym, t_sym);
[t, b] = ddm_rand_sym(mu, bound, delta_t, n, seed);
fprintf('  %-40s %6.4f    %6.4f\n', 'ddm_rand_sym, exact sampling', mean(b), mean(t));
% vector drift causes simulation of trajectories in steps of delta_t
[t, b] = ddm_rand_sym([mu mu], bound, delta_t, n, seed);
fprintf('  %-40s %6.4f    %6.4f\n', 'ddm_rand_sym, simulated', mean(b), mean(t));
fprintf('  %-40s %6.4f    %6.4f\n', 'exact, asymmetric bounds', p_asym, t_asym);
[t, b] = ddm_rand_asym(mu, b_lo, bound, delta_t, n, seed);
fprintf('  %-40s %6.4f    %6.4f\n', 'ddm_rand_asym, exact sampling', mean(b), mean(t));
[t, b] = ddm_rand_full(mu, 1, b_lo, bound, delta_t, n, 0, seed);
fprintf('  %-40s %6.4f    %6.4f\n', 'ddm_rand_full, exact sampling', mean(b), mean(t));
[t, b] = ddm_rand_full([mu mu], 1, b_lo, bound, delta_t, n, 0, seed);
fprintf('  %-40s %6.4f    %6.4f\n', 'ddm_rand_full, simulated', mean(b), mean(t));
fprintf(['  (simulated trajectories overshoot the bounds, which biases <T> ', ...
         'upwards)\n']);
