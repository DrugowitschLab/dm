function tests = test_ddm_rand
% tests of ddm_rand_sym, ddm_rand_asym and ddm_rand_full, run by run_tests
tests = {@sym_constant_vs_exact, @asym_constant_vs_exact, ...
         @full_constant_vs_exact, @sym_time_varying_vs_fpt, ...
         @asym_time_varying_vs_fpt, @full_leak_vs_fpt, @output_size, ...
         @seed, @errors, @invalid_values, @output_count, @numeric_types};
end


function check_samples(t, b, p_up, t_mean, extra_tol)
% checks samples against P(upper) and mean time within 5 standard errors,
% plus extra_tol for discretisation errors
if nargin < 5
    extra_tol = 0;
end
n = numel(t);
p_tol = 5 * sqrt(p_up * (1 - p_up) / n) + extra_tol;
t_tol = 5 * std(t) / sqrt(n) + extra_tol;
assert(abs(mean(b) - p_up) < p_tol, 'P(upper) %g vs. %g', mean(b), p_up);
assert(abs(mean(t) - t_mean) < t_tol, '<T> %g vs. %g', mean(t), t_mean);
end


function sym_constant_vs_exact
% includes |drift| * bound >= 1, which uses a different sampler
mus = [0.3, 0.8, 1.5, -1.5];
for i = 1:numel(mus)
    [t, b] = ddm_rand_sym(mus(i), 1.1, 1e-3, 20000, i);
    [p_up, t_mean] = exact_stats(mus(i), -1.1, 1.1);
    check_samples(t, b, p_up, t_mean);
end
end


function asym_constant_vs_exact
mus = [0.3, 1.5, -1.5];
for i = 1:numel(mus)
    [t, b] = ddm_rand_asym(mus(i), -0.9, 1.3, 1e-3, 20000, i);
    [p_up, t_mean] = exact_stats(mus(i), -0.9, 1.3);
    check_samples(t, b, p_up, t_mean);
end
end


function s = em_shift(dt, sig2)
% simulated trajectories in steps of dt overshoot the bounds on average by
% this shift, which is added to the bounds of the reference densities
s = 0.5826 * sqrt(sig2 * dt);
end


function full_constant_vs_exact
% for diffusion variance other than 1, trajectories are simulated
dt = 1e-3;
s = em_shift(dt, 1.5);
[t, b] = ddm_rand_full(0.8, 1.5, -0.9, 1.3, dt, 20000, 0, 1);
[p_up, t_mean] = exact_stats(0.8, -0.9 - s, 1.3 + s, 1.5);
check_samples(t, b, p_up, t_mean, 2 * dt);
[t, b] = ddm_rand_full(0.8, 1, -0.9, 1.3, dt, 20000, 0, 1);
[p_up, t_mean] = exact_stats(0.8, -0.9, 1.3);
check_samples(t, b, p_up, t_mean);
end


function sym_time_varying_vs_fpt
% trajectories are simulated in steps of dt
dt = 1e-3;
t = (0:2999) * dt;
mu = 0.5 + 0.2 * t;
bound = 1 + 0.5 * exp(-2 * t);
[g1, g2] = ddm_fpt(mu, bound + em_shift(dt, 1), dt, 10);
[p_up, t_mean] = fpt_stats(g1, g2, dt);
[t, b] = ddm_rand_sym(mu, bound, dt, 20000, 1);
check_samples(t, b, p_up, t_mean, 2 * dt);
end


function asym_time_varying_vs_fpt
dt = 1e-3;
t = (0:2999) * dt;
mu = 0.5 + 0.2 * t;
b_up = 1 + 0.5 * exp(-2 * t);
b_up_deriv = -exp(-2 * t);
s = em_shift(dt, 1);
[g1, g2] = ddm_fpt_full(mu, 1, -0.8 - s, b_up + s, 0, b_up_deriv, dt, 10);
[p_up, t_mean] = fpt_stats(g1, g2, dt);
[t, b] = ddm_rand_asym(mu, -0.8, b_up, dt, 20000, 1);
check_samples(t, b, p_up, t_mean, 2 * dt);
[t, b] = ddm_rand_full(mu, 1, -0.8, b_up, dt, 20000, 0, 2);
check_samples(t, b, p_up, t_mean, 2 * dt);
end


function full_leak_vs_fpt
dt = 1e-3;
s = em_shift(dt, 1.5);
[g1, g2] = ddm_fpt_full(0.8, 1.5, -1 - s, 1.2 + s, 0, 0, dt, 20, 0.5);
[p_up, t_mean] = fpt_stats(g1, g2, dt);
[t, b] = ddm_rand_full(0.8, 1.5, -1, 1.2, dt, 20000, 0.5, 1);
check_samples(t, b, p_up, t_mean, 2 * dt);
end


function output_size
[t, b] = ddm_rand_sym(0.5, 1, 1e-3, 10);
assert(isequal(size(t), [1 10]) && isequal(size(b), [1 10]));
assert(isa(t, 'double') && islogical(b));
[t, b] = ddm_rand_asym(0.5, -1, 1, 1e-3, 10);
assert(isequal(size(t), [1 10]) && isequal(size(b), [1 10]));
assert(isa(t, 'double') && islogical(b));
[t, b] = ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10);
assert(isequal(size(t), [1 10]) && isequal(size(b), [1 10]));
assert(isa(t, 'double') && islogical(b));
end


function seed
fs = {@(s) ddm_rand_sym(0.5, 1, 1e-3, 20, s), ...
      @(s) ddm_rand_sym([0.5 0.6], 1, 1e-3, 20, s), ...
      @(s) ddm_rand_asym(0.5, -1, 1, 1e-3, 20, s), ...
      @(s) ddm_rand_asym([0.5 0.6], -1, 1, 1e-3, 20, s), ...
      @(s) ddm_rand_full(0.5, 1, -1, 1, 1e-3, 20, 0, s), ...
      @(s) ddm_rand_full([0.5 0.6], 1, -1, 1, 1e-3, 20, 0.5, s)};
for i = 1:numel(fs)
    [t1, b1] = fs{i}(5);
    [t2, b2] = fs{i}(5);
    [t3, ~] = fs{i}(6);
    % seed 0 uses a random seed
    [t4, ~] = fs{i}(0);
    [t5, ~] = fs{i}(0);
    assert(isequal(t1, t2) && isequal(b1, b2), 'same seed, function %d', i);
    assert(~isequal(t1, t3), 'different seeds, function %d', i);
    assert(~isequal(t4, t5), 'random seeds, function %d', i);
end
end


function errors
expect_error(@() ddm_rand_sym(0.5, 1, 1e-3), 'ddm_rand_sym:WrongInputs');
expect_error(@() ddm_rand_sym(0.5, 1, 1e-3, 10, 1, 1), 'ddm_rand_sym:WrongInputs');
expect_error(@() ddm_rand_sym(0.5, 1, 0, 10), 'ddm_rand_sym:WrongInput');
expect_error(@() ddm_rand_sym(0.5, 1, 1e-3, 0), 'ddm_rand_sym:WrongInput');
expect_error(@() ddm_rand_sym(0.5, [1 1; 1 1], 1e-3, 10), 'ddm_rand_sym:WrongInput');
expect_error(@() ddm_rand_asym(0.5, -1, 1, 1e-3), 'ddm_rand_asym:WrongInputs');
expect_error(@() ddm_rand_asym(0.5, -1, 1, 1e-3, 10, 1, 1), 'ddm_rand_asym:WrongInputs');
expect_error(@() ddm_rand_asym(0.5, -1, 1, 0, 10), 'ddm_rand_asym:WrongInput');
expect_error(@() ddm_rand_asym(0.5, -1, 1, 1e-3, 0), 'ddm_rand_asym:WrongInput');
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3), 'ddm_rand_full:WrongInputs');
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10, 0, 1, 1), 'ddm_rand_full:WrongInputs');
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 0, 10), 'ddm_rand_full:WrongInput');
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 0), 'ddm_rand_full:WrongInput');
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10, -0.5), 'ddm_rand_full:WrongInput');
end


function output_count
fs = {@() ddm_rand_sym(0.5, 1, 1e-3, 10, 3), ...
      @() ddm_rand_asym(0.5, -1, 1, 1e-3, 10, 3), ...
      @() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10, 0, 3)};
ids = {'ddm_rand_sym:WrongOutputs', 'ddm_rand_asym:WrongOutputs', ...
       'ddm_rand_full:WrongOutputs'};
for i = 1:numel(fs)
    [t, ~] = fs{i}();
    t1 = fs{i}();
    assert(isequal(t, t1), 'one output, function %d', i);
    fs{i}();
    assert(isequal(t, ans), 'no output, function %d', i);
    expect_too_many_outputs(fs{i}, ids{i});
end
end


function numeric_types
% non-double numeric arguments are converted to double
[t1, b1] = ddm_rand_sym(0.5, 1, 0.0625, 10, 3);
[t2, b2] = ddm_rand_sym(single(0.5), int32(1), single(0.0625), int32(10), uint16(3));
assert(isequal(t1, t2) && isequal(b1, b2));
[t1, b1] = ddm_rand_asym([0.5 0.25], -1, 1, 0.0625, 10, 3);
[t2, b2] = ddm_rand_asym(single([0.5 0.25]), int8(-1), 1, 0.0625, uint8(10), 3);
assert(isequal(t1, t2) && isequal(b1, b2));
[t1, b1] = ddm_rand_full(0.5, 1, -1, 1, 0.0625, 10, 0.5, 3);
[t2, b2] = ddm_rand_full(0.5, int32(1), -1, 1, 0.0625, int64(10), single(0.5), int32(3));
assert(isequal(t1, t2) && isequal(b1, b2));
expect_error(@() ddm_rand_sym(0.5, 1, 0.01, '1'), 'ddm_rand_sym:WrongInput');
end


function invalid_values
id = 'ddm_rand_sym:WrongInput';
bad_counts = {0.5, 10.5, 2^31, Inf, NaN, -1};
for i = 1:numel(bad_counts)
    expect_error(@() ddm_rand_sym(0.5, 1, 1e-3, bad_counts{i}), id);
end
bad_seeds = {1.5, 2^31, -2^31 - 1, NaN};
for i = 1:numel(bad_seeds)
    expect_error(@() ddm_rand_sym(0.5, 1, 1e-3, 10, bad_seeds{i}), id);
end
% would not terminate with infinite bounds
expect_error(@() ddm_rand_sym(0.5, Inf, 1e-3, 10), id);
expect_error(@() ddm_rand_sym([0.5 0.5], [1 Inf], 1e-3, 10), id);
expect_error(@() ddm_rand_sym(NaN, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_sym(0.5, 0, 1e-3, 10), id);
expect_error(@() ddm_rand_sym(0.5, 1, Inf, 10), id);
expect_error(@() ddm_rand_sym([], 1, 1e-3, 10), id);
id = 'ddm_rand_asym:WrongInput';
expect_error(@() ddm_rand_asym(0.5, 0.1, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_asym(0.5, -1, -0.1, 1e-3, 10), id);
expect_error(@() ddm_rand_asym(0.5, -Inf, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_asym(0.5, -1, 1, 1e-3, 10.5), id);
id = 'ddm_rand_full:WrongInput';
expect_error(@() ddm_rand_full(0.5, 0, -1, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_full(0.5, [1 -1], -1, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_full(0.5, 1, 0.1, 1, 1e-3, 10), id);
expect_error(@() ddm_rand_full(0.5, 1, -1, -0.1, 1e-3, 10), id);
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10, Inf), id);
expect_error(@() ddm_rand_full(0.5, 1, -1, 1, 1e-3, 10, 0, 0.5), id);
end
