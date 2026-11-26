"""The life-cycle household with income risk, solved by backward induction on a grid.

Lecture 10 of ECU44291. This is Lecture 3's grid household (lecture03/code/src/lifecycle.py, public)
with one more state: productivity z, a Markov chain with transition matrix P. While working, income is
(1 - tau) * w * e_j * exp(z); the pension is certain. Prices R and w are fixed: no general equilibrium.

With one productivity state (z = [0.0], P = [[1.0]]) and grid_power = 1 this is Lecture 3's household.
"""
import numpy as np

DEFAULT = dict(J=60, J_R=45, beta=0.96, R=1.04, sigma=2.0, w=1.0, tau=0.0,
               repl=0.4, a_max=60.0, n_a=400, grid_power=2.0)


def params(**overrides):
    p = dict(DEFAULT)
    p.update(overrides)
    return p


def utility(c, sigma):
    if sigma == 1.0:
        return np.log(c)
    return c ** (1 - sigma) / (1 - sigma)


def efficiency_profile(J, J_R):
    """Lecture 3's hump-shaped age-efficiency units, mean one over working life."""
    j = np.arange(1, J + 1)
    e = np.exp(0.06 * j - 0.0012 * j**2)
    e = e / e[:J_R].mean()
    e[J_R:] = 0.0
    return e


def asset_grid(p):
    """n_a points from 0 to a_max. grid_power = 1: evenly spaced. Above 1: more points near zero."""
    return p["a_max"] * np.linspace(0.0, 1.0, p["n_a"]) ** p["grid_power"]


def stationary(P):
    """psi with psi = psi P and the entries summing to one."""
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def income_table(p, z, P):
    """Income at each age and productivity state: an array of shape (J, n_z).

    exp(z) is scaled so that its average over the chain's stationary distribution is one,
    so average income at each working age is the same as with no risk.
    """
    e = efficiency_profile(p["J"], p["J_R"])
    level = np.exp(z) / (stationary(P) @ np.exp(z))
    y = (1 - p["tau"]) * p["w"] * e[:, None] * level[None, :]
    y[p["J_R"]:, :] = p["repl"] * p["w"]                # the pension: the same in every state
    return y


def solve_household_risk(p, z, P):
    """Backward induction over age, with assets and productivity as the two states.

    Returns a_grid; V of shape (J+1, n_a, n_z), with V[J] = 0; policy of shape (J, n_a, n_z),
    the index of next period's assets; and the income table y of shape (J, n_z).
    """
    J, R, beta, sigma = p["J"], p["R"], p["beta"], p["sigma"]
    a = asset_grid(p)
    n_a, n_z = len(a), len(z)
    y = income_table(p, z, P)
    V = np.zeros((J + 1, n_a, n_z))                     # V[J] = 0: nothing after death
    policy = np.zeros((J, n_a, n_z), dtype=int)
    for j in range(J - 1, -1, -1):                      # backward: last age first
        EV = V[j + 1] @ P.T                             # EV[a', z] = sum over z' of P[z, z'] V[j+1][a', z']
        for iz in range(n_z):                           # one productivity state at a time
            c = R * a[:, None] + y[j, iz] - a[None, :]  # rows: assets today; columns: assets tomorrow
            u = np.full(c.shape, -np.inf)
            u[c > 0] = utility(c[c > 0], sigma)
            value = u + beta * EV[:, iz][None, :]
            policy[j, :, iz] = value.argmax(axis=1)
            V[j, :, iz] = value.max(axis=1)
    return dict(a_grid=a, V=V, policy=policy, y=y)


def simulate_lives(sol, p, P, N, rng, z0=None):
    """N households from age 1 with no assets. Returns assets (N, J+1), consumption (N, J), z index (N, J).

    The first productivity state is drawn from the stationary distribution unless z0 (an index) is given.
    Later states are drawn from the row of P for the current state (inverse-CDF sampling).
    """
    a, policy, y, R, J = sol["a_grid"], sol["policy"], sol["y"], p["R"], p["J"]
    cum = np.cumsum(P, axis=1)
    n_z = P.shape[0]
    if z0 is None:
        iz = np.minimum(np.searchsorted(np.cumsum(stationary(P)), rng.random(N)), n_z - 1)
    else:
        iz = np.full(N, z0)
    ia = np.zeros(N, dtype=int)
    assets = np.zeros((N, J + 1))
    cons = np.zeros((N, J))
    zs = np.zeros((N, J), dtype=int)
    for j in range(J):
        zs[:, j] = iz
        nxt = policy[j, ia, iz]
        cons[:, j] = R * a[ia] + y[j, iz] - a[nxt]
        assets[:, j + 1] = a[nxt]
        ia = nxt
        u = rng.random(N)
        iz = np.minimum((u[:, None] > cum[iz]).sum(axis=1), n_z - 1)
    return assets, cons, zs
