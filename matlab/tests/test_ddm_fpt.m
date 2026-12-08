function tests = test_ddm_fpt
% tests of ddm_fpt and ddm_fpt_full, run by run_tests
tests = {@constant_vs_exact, @full_constant_vs_exact, @output_size, ...
         @row_and_column_vectors, @fpt_is_full_with_symmetric_bounds, ...
         @time_varying_bound_vs_full, @weighted_constant_is_unweighted, ...
         @weighted_vs_full, @weighted_zero_weights, @leak, @mnorm, @mnorm_no_is_default, ...
         @t_max_below_delta_t, @errors, @full_errors, @invalid_values, ...
         @full_invalid_values, @output_count, @numeric_types};
end


function constant_vs_exact
dt = 1e-3;
[g1, g2] = ddm_fpt(0.8, 1.1, dt, 10);
[p_up, t_mean, mass] = fpt_stats(g1, g2, dt);
[p_exact, t_exact] = exact_stats(0.8, -1.1, 1.1);
assert(abs(mass - 1) < dt, 'mass %g', mass);
assert(abs(p_up - p_exact) < 1e-6, 'P(upper) %g vs. %g', p_up, p_exact);
assert(abs(t_mean - t_exact) < dt, '<T> %g vs. %g', t_mean, t_exact);
end


function full_constant_vs_exact
dt = 1e-3;
[g1, g2] = ddm_fpt_full(0.8, 1.5, -0.9, 1.3, 0, 0, dt, 10);
[p_up, t_mean, mass] = fpt_stats(g1, g2, dt);
[p_exact, t_exact] = exact_stats(0.8, -0.9, 1.3, 1.5);
assert(abs(mass - 1) < dt, 'mass %g', mass);
assert(abs(p_up - p_exact) < 1e-6, 'P(upper) %g vs. %g', p_up, p_exact);
assert(abs(t_mean - t_exact) < dt, '<T> %g vs. %g', t_mean, t_exact);
end


function output_size
[g1, g2] = ddm_fpt(0.5, 1, 0.01, 2);
assert(isequal(size(g1), [1 200]) && isequal(size(g2), [1 200]));
assert(isa(g1, 'double') && isa(g2, 'double'));
[g1, g2] = ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 2);
assert(isequal(size(g1), [1 200]) && isequal(size(g2), [1 200]));
end


function row_and_column_vectors
dt = 0.005;
mu = 0.5 + 0.1 * (0:99);
bound = 1 + 0.5 * exp(-(0:99) * dt);
[g1, g2] = ddm_fpt(mu, bound, dt, 1);
[h1, h2] = ddm_fpt(mu', bound', dt, 1);
assert(isequal(g1, h1) && isequal(g2, h2));
end


function fpt_is_full_with_symmetric_bounds
dt = 0.005;
[g1, g2] = ddm_fpt(0.8, 1.1, dt, 2);
[h1, h2] = ddm_fpt_full(0.8, 1, -1.1, 1.1, 0, 0, dt, 2);
assert(max(abs([g1 - h1, g2 - h2])) < 1e-7);
end


function time_varying_bound_vs_full
dt = 1e-3;
t = (0:2999) * dt;
mu = 0.5 + 0.2 * t;
bound = 1 + 0.5 * exp(-2 * t);
bound_deriv = -exp(-2 * t);
[g1, g2] = ddm_fpt(mu, bound, dt, 3);
[h1, h2] = ddm_fpt_full(mu, 1, -bound, bound, -bound_deriv, bound_deriv, dt, 3);
[p_g, t_g] = fpt_stats(g1, g2, dt);
[p_h, t_h] = fpt_stats(h1, h2, dt);
assert(abs(p_g - p_h) < 1e-3 && abs(t_g - t_h) < 1e-2, ...
       'P(upper) %g vs. %g, <T> %g vs. %g', p_g, p_h, t_g, t_h);
end


function weighted_constant_is_unweighted
dt = 0.005;
% a = 1 results in dx = k dt + dW
[g1, g2] = ddm_fpt(1, 1.1, dt, 2, 0.7);
[h1, h2] = ddm_fpt(0.7, 1.1, dt, 2);
[p_g, t_g] = fpt_stats(g1, g2, dt);
[p_h, t_h] = fpt_stats(h1, h2, dt);
assert(abs(p_g - p_h) < 1e-3 && abs(t_g - t_h) < 1e-2, ...
       'P(upper) %g vs. %g, <T> %g vs. %g', p_g, p_h, t_g, t_h);
end


function weighted_vs_full
dt = 1e-3;
t = (1:3000) * dt;
a = 1 + 0.5 * cos(t * 2 * pi);
k = 1.5;
bound = 1 + 0.5 * exp(-2 * t);
bound_deriv = -exp(-2 * t);
% dx = a (k a dt + dW) is drift k a^2 and diffusion variance a^2
[g1, g2] = ddm_fpt(a, bound, dt, 3, k);
[h1, h2] = ddm_fpt_full(k * a.^2, a.^2, -bound, bound, -bound_deriv, ...
                        bound_deriv, dt, 3);
[p_g, t_g] = fpt_stats(g1, g2, dt);
[p_h, t_h] = fpt_stats(h1, h2, dt);
assert(abs(p_g - p_h) < 1e-2 && abs(t_g - t_h) < 2e-2, ...
       'P(upper) %g vs. %g, <T> %g vs. %g', p_g, p_h, t_g, t_h);
end


function weighted_zero_weights
dt = 0.005;
% leading zero weights delay the densities, as x(t) = 0 until then
[g1, g2] = ddm_fpt([zeros(1, 100), 0.8], 1.1, dt, 4, 0.7);
[h1, h2] = ddm_fpt(0.8, 1.1, dt, 4, 0.7);
assert(all(g1(1:100) == 0) && all(g2(1:100) == 0));
assert(max(abs([g1(101:end) - h1(1:end-100), g2(101:end) - h2(1:end-100)])) < 1e-12);
% zero weights in between match tiny weights, and densities are 0 while
% weights are 0 and the bound is constant
t = (0:799) * dt;
zero = (t >= 0.5 & t < 1) | (t >= 2 & t < 2.5);
a = 0.8 + 0.3 * cos(3 * t);
a(zero) = 0;
a_eps = a;
a_eps(zero) = 1e-6;
bounds = {1.1, 0.6 + 0.7 * exp(-t)};
for i = 1:numel(bounds)
    [g1, g2] = ddm_fpt(a, bounds{i}, dt, 4, 0.7);
    [h1, h2] = ddm_fpt(a_eps, bounds{i}, dt, 4, 0.7);
    assert(all(isfinite([g1, g2])), 'bound %d', i);
    assert(max(abs([g1 - h1, g2 - h2])) < 1e-8, 'bound %d', i);
end
[g1, g2] = ddm_fpt(a, 1.1, dt, 4, 0.7);
assert(all(g1(zero) == 0) && all(g2(zero) == 0));
% all-zero weights never reach the bound
[g1, g2] = ddm_fpt(0, 1.1, dt, 1, 0.7);
assert(all(g1 == 0) && all(g2 == 0));
end


function leak
dt = 1e-3;
[g1, g2] = ddm_fpt_full(0.8, 1, -1, 1, 0, 0, dt, 20, 0.5);
[h1, h2] = ddm_fpt_full(0.8, 1, -1, 1, 0, 0, dt, 20, 0);
[~, t_g, mass] = fpt_stats(g1, g2, dt);
[p_h, t_h] = fpt_stats(h1, h2, dt);
assert(abs(mass - 1) < 1e-2, 'mass %g', mass);
% leak slows down accumulation
assert(t_g > t_h, '<T> %g vs. %g', t_g, t_h);
% tiny leak is close to no leak
[g1, g2] = ddm_fpt_full(0.8, 1, -1, 1, 0, 0, dt, 20, 1e-6);
[p_g, t_g] = fpt_stats(g1, g2, dt);
assert(abs(p_g - p_h) < 1e-3 && abs(t_g - t_h) < 1e-2, ...
       'P(upper) %g vs. %g, <T> %g vs. %g', p_g, p_h, t_g, t_h);
end


function mnorm
dt = 1e-3;
[g1, g2] = ddm_fpt(0.5, 1.5, dt, 1);
[h1, h2] = ddm_fpt(0.5, 1.5, dt, 1, 'mnorm', 'yes');
[~, ~, mass_g] = fpt_stats(g1, g2, dt);
[~, ~, mass_h] = fpt_stats(h1, h2, dt);
assert(mass_g < 0.9 && abs(mass_h - 1) < 1e-12, 'masses %g, %g', mass_g, mass_h);
% mass is added to the last elements, preserving P(upper)
assert(isequal(g1(1:end-1), h1(1:end-1)) && isequal(g2(1:end-1), h2(1:end-1)));
assert(abs(sum(g1) / (sum(g1) + sum(g2)) - sum(h1) / (sum(h1) + sum(h2))) < 1e-12);
[h1, h2] = ddm_fpt_full(0.5, 1, -1.5, 1.5, 0, 0, dt, 1, 'mnorm', 'yes');
[~, ~, mass_h] = fpt_stats(h1, h2, dt);
assert(abs(mass_h - 1) < 1e-12, 'mass %g', mass_h);
[h1, h2] = ddm_fpt(1, 1.5, dt, 1, 0.5, 'mnorm', 'yes');
[~, ~, mass_h] = fpt_stats(h1, h2, dt);
assert(abs(mass_h - 1) < 1e-12, 'mass %g', mass_h);
end


function mnorm_no_is_default
[g1, g2] = ddm_fpt(0.5, 1.5, 0.01, 1);
[h1, h2] = ddm_fpt(0.5, 1.5, 0.01, 1, 'mnorm', 'no');
assert(isequal(g1, h1) && isequal(g2, h2));
end


function t_max_below_delta_t
% at least one time step is computed
[g1, g2] = ddm_fpt(0.5, 1, 0.01, 0.01);
assert(isequal(size(g1), [1 1]) && isequal(size(g2), [1 1]));
[g1, g2] = ddm_fpt(0.5, 1, 0.01, 1e-5);
assert(isequal(size(g1), [1 1]) && isequal(size(g2), [1 1]));
[g1, g2] = ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1e-5);
assert(isequal(size(g1), [1 1]) && isequal(size(g2), [1 1]));
% densities that underflow to 0 have their mass split equally by mnorm
[g1, g2] = ddm_fpt(0.5, 1, 1e-4, 1e-4, 'mnorm', 'yes');
assert(abs(g1 * 1e-4 - 0.5) < 1e-12 && abs(g2 * 1e-4 - 0.5) < 1e-12);
end


function errors
expect_error(@() ddm_fpt(0.5, 1, 0.01), 'ddm_fpt:WrongInputs');
expect_error(@() ddm_fpt([0.5 1; 1 1], 1, 0.01, 1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1i, 0.01, 1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, [0.01 0.02], 1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0, 1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, -0.01, 1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0.01, -1), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0.01, 1, 'mnorm'), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0.01, 1, 'mnorm', 'maybe'), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0.01, 1, 'norm', 'yes'), 'ddm_fpt:WrongInput');
expect_error(@() ddm_fpt(0.5, 1, 0.01, 1, 'mnorm', 'yes', 1), 'ddm_fpt:WrongInputs');
expect_error(@() ddm_fpt(0.5, 1, 0.01, 1, [1 2]), 'ddm_fpt:WrongInput');
end


function invalid_values
id = 'ddm_fpt:WrongInput';
bad_vectors = {NaN, [0.5 Inf], -Inf, [], zeros(1, 0)};
for i = 1:numel(bad_vectors)
    expect_error(@() ddm_fpt(bad_vectors{i}, 1, 0.01, 1), id);
    expect_error(@() ddm_fpt(0.5, bad_vectors{i}, 0.01, 1), id);
end
bad_scalars = {NaN, Inf, -Inf};
for i = 1:numel(bad_scalars)
    expect_error(@() ddm_fpt(0.5, 1, bad_scalars{i}, 1), id);
    expect_error(@() ddm_fpt(0.5, 1, 0.01, bad_scalars{i}), id);
    expect_error(@() ddm_fpt(1, 1, 0.01, 1, bad_scalars{i}), id);
end
expect_error(@() ddm_fpt(0.5, 1, 1e-12, 1), id);
expect_error(@() ddm_fpt(0.5, 0, 0.01, 1), id);
expect_error(@() ddm_fpt(0.5, -1, 0.01, 1), id);
expect_error(@() ddm_fpt(0.5, [0 1], 0.01, 1), id);
end


function full_invalid_values
id = 'ddm_fpt_full:WrongInput';
expect_error(@() ddm_fpt_full(NaN, 1, -1, 1, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 0, -1, 1, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, [1 -1], -1, 1, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, Inf, -1, 1, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, 0, 1, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, -0.5, 0, 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, [0 NaN], 0, 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, [], 0.01, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, Inf, 1), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, NaN), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, Inf), id);
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, NaN), id);
end


function output_count
[g1, g2] = ddm_fpt(0.5, 1, 0.01, 1);
h1 = ddm_fpt(0.5, 1, 0.01, 1);
assert(isequal(g1, h1));
ddm_fpt(0.5, 1, 0.01, 1);
assert(isequal(g1, ans));
[g1, g2] = ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, 'mnorm', 'yes');
h1 = ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, 'mnorm', 'yes');
assert(isequal(g1, h1));
expect_too_many_outputs(@() ddm_fpt(0.5, 1, 0.01, 1), 'ddm_fpt:WrongOutputs');
expect_too_many_outputs(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1), ...
                        'ddm_fpt_full:WrongOutputs');
end


function numeric_types
% non-double numeric arguments are converted to double; the used values are
% exactly representable in all types
[g1, g2] = ddm_fpt([0.5 0.25], [1 2], 0.0625, 2);
types = {@single, @int32, @uint8, @int64};
for i = 1:numel(types)
    to_type = types{i};
    if i == 1
        [h1, h2] = ddm_fpt(to_type([0.5 0.25]), to_type([1 2]), to_type(0.0625), ...
                           to_type(2));
    else
        % integer types cannot hold the non-integer values
        [h1, h2] = ddm_fpt([0.5 0.25], to_type([1 2]), 0.0625, to_type(2));
    end
    assert(isequal(g1, h1) && isequal(g2, h2), 'type %s', func2str(to_type));
end
[g1, g2] = ddm_fpt(single(1), 1, 0.0625, 2, single(0.5));
[h1, h2] = ddm_fpt(1, 1, 0.0625, 2, 0.5);
assert(isequal(g1, h1) && isequal(g2, h2));
[g1, g2] = ddm_fpt_full(single(0.5), int8(1), int16(-1), 1, 0, 0, 0.0625, 2, single(0.5));
[h1, h2] = ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.0625, 2, 0.5);
assert(isequal(g1, h1) && isequal(g2, h2));
% non-numeric and complex arguments are rejected
id = 'ddm_fpt:WrongInput';
expect_error(@() ddm_fpt(true, 1, 0.01, 1), id);
expect_error(@() ddm_fpt({0.5}, 1, 0.01, 1), id);
expect_error(@() ddm_fpt(single(0.5i), 1, 0.01, 1), id);
expect_error(@() ddm_fpt(single(NaN), 1, 0.01, 1), id);
end


function full_errors
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01), 'ddm_fpt_full:WrongInputs');
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0, 1), 'ddm_fpt_full:WrongInput');
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, -0.5), 'ddm_fpt_full:WrongInput');
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, [1 2]), 'ddm_fpt_full:WrongInput');
expect_error(@() ddm_fpt_full(0.5, 1, -1, 1, 0, 0, 0.01, 1, 0, 'mnorm'), 'ddm_fpt_full:WrongInput');
expect_error(@() ddm_fpt_full(0.5, 'a', -1, 1, 0, 0, 0.01, 1), 'ddm_fpt_full:WrongInput');
end
