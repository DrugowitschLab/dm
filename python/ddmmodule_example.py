"""Example use of the ddm module.

Computes first-passage time densities and draws samples for a diffusion model
with constant drift and bounds, compares them with analytical values, and
illustrates time-varying (collapsing) bounds. Run after installing the module
with "pip install ." in the repository root.
"""

import numpy as np

import ddm

mu = 1.0         # drift
bound = 1.0      # bounds at -bound and bound
b_lo = -1.5      # lower bound for asymmetric bounds
dt = 0.001       # time step
tmax = 10.0      # maximum time for densities
n = 10000        # number of samples
seed = 1234      # random number generator seed (0 for random seed)


def stats(g1, g2):
    """Returns P(upper bound) and mean first-passage time from densities."""
    t = dt * np.arange(1, len(g1) + 1)
    mass = (g1.sum() + g2.sum()) * dt
    return g1.sum() * dt / mass, np.sum(t * (g1 + g2)) * dt / mass


def row(label, p_up, t_mean):
    print(f"  {label:<40}{p_up:.4f}  {t_mean:.4f}")


# analytical values for constant drift and bounds
p_up_sym = 1 / (1 + np.exp(-2 * mu * bound))
t_mean_sym = bound / mu * np.tanh(mu * bound)
p_up_asym = np.expm1(-2 * mu * b_lo) / (np.exp(-2 * mu * b_lo) - np.exp(-2 * mu * bound))
t_mean_asym = (p_up_asym * bound + (1 - p_up_asym) * b_lo) / mu

print(f"Drift {mu}, symmetric bounds at +/-{bound}, or asymmetric bounds at {b_lo} and {bound}")
print()
print(f"  {'First-passage time densities':<40}P(upper) <T>")
row("analytical, symmetric bounds", p_up_sym, t_mean_sym)
# drift and bounds can be scalars, lists, or NumPy arrays
g1, g2 = ddm.fpt(mu, bound, dt, tmax)
row("fpt()", *stats(g1, g2))
g1, g2 = ddm.fpt_full(mu=mu, sig2=1.0, b_lo=-bound, b_up=bound, b_lo_deriv=0.0,
                      b_up_deriv=0.0, dt=dt, tmax=tmax)
row("fpt_full()", *stats(g1, g2))
row("analytical, asymmetric bounds", p_up_asym, t_mean_asym)
g1, g2 = ddm.fpt_full(mu, 1.0, b_lo, bound, 0.0, 0.0, dt, tmax)
row("fpt_full()", *stats(g1, g2))

print()
print(f"  {f'Statistics of {n} samples':<40}P(upper) <T>")
t, b = ddm.rand_sym(mu, bound, dt, n, seed=seed)
row("rand_sym(), fast exact sampling", b.mean(), t.mean())
# vector drift causes simulation of trajectories in steps of dt
t, b = ddm.rand_sym([mu, mu], bound, dt, n, seed=seed)
row("rand_sym(), simulated trajectories", b.mean(), t.mean())
t, b = ddm.rand_asym(mu, b_lo, bound, dt, n, seed=seed)
row("rand_asym(), fast exact sampling", b.mean(), t.mean())
t, b = ddm.rand_asym([mu, mu], b_lo, bound, dt, n, seed=seed)
row("rand_asym(), simulated trajectories", b.mean(), t.mean())
print("  (simulated trajectories overshoot the bounds, which biases <T> upwards)")

print()
print(f"  {'Bound collapsing from 1.5 to 0.5 at t=2':<40}P(upper) <T>")
bound_t = np.maximum(1.5 - 0.5 * np.arange(0, 2, dt), 0.5)
g1, g2 = ddm.fpt(mu, bound_t, dt, tmax)
row("fpt()", *stats(g1, g2))
t, b = ddm.rand_sym(mu, bound_t, dt, n, seed=seed)
row("rand_sym(), simulated trajectories", b.mean(), t.mean())

# densities until t = 1 miss the probability mass of later times, which
# mnorm=True adds to the last elements
g1, g2 = ddm.fpt(mu, bound_t, dt, 1.0)
h1, h2 = ddm.fpt(mu, bound_t, dt, 1.0, mnorm=True)
print()
print(f"Probability mass of densities until t=1: {(g1.sum() + g2.sum()) * dt:.4f}, "
      f"with mnorm=True: {(h1.sum() + h2.sum()) * dt:.4f}")
