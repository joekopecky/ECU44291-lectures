"""A heterogeneous-agent economy: last week's household with income risk, closed in general equilibrium.

Lecture 11 of ECU44291. Two things you already have, put together:
  - the household with income risk, solved at given prices (src/household_risk.py, Lecture 10);
  - the equilibrium loop: guess K, get prices from the firm, solve the household, add up, update with
    damping (method card 7).
The new step is the adding up. Households of the same age now hold different amounts, so we keep track of
the share of them at every level of assets and productivity (the distribution), and K is its average.

Run: python het_agents_demo.py     (under a minute)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
import household_risk as hr      # noqa: E402
from markov import tauchen      # noqa: E402

ALPHA, DELTA = 0.3, 0.06                  # the firm: capital share and depreciation (Lecture 7's values)
DAMPING, TOL, MAX_ITER = 0.5, 1e-4, 100   # the loop

# Lecture 7's economy: the same economy with no income risk, from its own continuous-choice solver.
# (With everyone of an age alike, a household on a grid makes total saving jump, and this loop cannot
# settle: Lecture 7, "Why the grid gets in the way".)
LECTURE_7 = dict(K=2.970, KY=2.62, r=0.0545, w=1.058)


def firm_prices(K, L):
    """Net return and wage from the firm's first-order conditions."""
    r = ALPHA * (K / L) ** (ALPHA - 1) - DELTA
    w = (1 - ALPHA) * (K / L) ** ALPHA
    return r, w


def distribution(policy, P):
    """dist[j, i, k]: the share of age-j households with assets a_grid[i] and productivity state k.

    Last week's simulation with every possible life followed at once. Everyone starts with no assets.
    At each age the policy says which assets each group moves to, and row k of P how the group splits
    across tomorrow's productivity states.
    """
    J, n_a, n_z = policy.shape
    dist = np.zeros((J, n_a, n_z))
    dist[0, 0, :] = hr.stationary(P)
    for j in range(J - 1):
        for k in range(n_z):
            arrive = np.bincount(policy[j, :, k], weights=dist[j, :, k], minlength=n_a)   # share arriving at each a'
            dist[j + 1] += np.outer(arrive, P[k])
    return dist


def households_at(K, p, z, P):
    """Prices from K, the household's problem at those prices, and the distribution that results."""
    J, J_R = p["J"], p["J_R"]
    L = hr.efficiency_profile(J, J_R).mean()         # efficiency units per person
    tau = p["repl"] * (J - J_R) / J / L              # the pension budget balances
    r, w = firm_prices(K, L)
    hp = dict(p, R=1 + r, w=w, tau=tau)
    sol = hr.solve_household_risk(hp, z, P)
    dist = distribution(sol["policy"], P)
    assets_by_age = dist.sum(axis=2) @ sol["a_grid"]         # average assets at each age
    return dict(K=K, L=L, r=r, w=w, tau=tau, hp=hp, sol=sol, dist=dist, assets_by_age=assets_by_age)


def solve_economy(p, z, P, K0=4.0, show=False):
    """Damped Gauss-Seidel on K. Returns the households at the equilibrium K."""
    K = K0
    for n in range(1, MAX_ITER + 1):
        hh = households_at(K, p, z, P)
        K_new = hh["assets_by_age"].mean()           # K = sum over ages of (cohort share) x (average assets)
        if show:
            print(f"   step {n:2d}: guess {K:.4f}, households supply {K_new:.4f}")
        if not np.isfinite(K_new) or K_new <= 0:
            raise RuntimeError(f"left the domain at step {n}: K_new = {K_new}")
        if abs(K_new - K) < TOL:
            hh["iterations"], hh["K_supplied"] = n, K_new
            return hh
        K = DAMPING * K_new + (1 - DAMPING) * K
    raise RuntimeError(f"no convergence in {MAX_ITER} steps")


def lorenz(a_grid, share):
    """Households ordered from poorest to richest: the share of them, and the share of all wealth they hold."""
    pop = np.concatenate([[0.0], np.cumsum(share)])
    wealth = np.concatenate([[0.0], np.cumsum(share * a_grid)])
    return pop / pop[-1], wealth / wealth[-1]


def gini(pop, wealth):
    """Zero if everyone holds the same; one if one household holds everything."""
    return 1 - np.sum(np.diff(pop) * (wealth[1:] + wealth[:-1]))


def summary(hh):
    """The aggregates, the distribution of wealth, and three checks."""
    K, L, sol, dist = hh["K"], hh["L"], hh["sol"], hh["dist"]
    a, y, policy = sol["a_grid"], sol["y"], sol["policy"]
    J = dist.shape[0]
    Y = K ** ALPHA * L ** (1 - ALPHA)
    share = dist.sum(axis=(0, 2)) / J                        # all ages together: share of households at each a
    pop, wealth = lorenz(a, share)
    cons = hh["hp"]["R"] * a[None, :, None] + y[:, None, :] - a[policy]      # consumption at every (age, a, z)
    C = (dist * cons).sum() / J
    return dict(
        K=K, Y=Y, KY=K / Y, r=hh["r"], w=hh["w"], iterations=hh["iterations"],
        gini=gini(pop, wealth),
        top10=1 - np.interp(0.90, pop, wealth),              # share of wealth held by the richest tenth
        top1=1 - np.interp(0.99, pop, wealth),
        bottom50=np.interp(0.50, pop, wealth),               # and by the poorer half
        no_wealth=share[0],                                  # share of households holding nothing
        capital_gap=hh["K_supplied"] - K,                    # check: capital supplied = capital used
        goods_gap=Y - C - DELTA * K,                         # check: output = consumption + replacing capital
        at_top=share[-1],                                    # check: nobody at the top of the asset grid
    )


if __name__ == "__main__":
    p = hr.params()
    z, P = tauchen(15, 0.9, 0.2)                             # last week's income process
    print("solving the economy with income risk")
    s = summary(solve_economy(p, z, P, show=True))

    print(f"\n{'':36s}{'Lecture 7':>12s}{'income risk':>14s}")
    for label, key, fmt in [("capital K", "K", "{:.3f}"), ("capital-output ratio K/Y", "KY", "{:.2f}"),
                            ("interest rate r", "r", "{:.2%}"), ("wage w", "w", "{:.3f}")]:
        print(f"{label:36s}{fmt.format(LECTURE_7[key]):>12s}{fmt.format(s[key]):>14s}")
    print()
    for label, key, fmt in [("Gini of wealth", "gini", "{:.2f}"), ("wealth held by the richest 10%", "top10", "{:.0%}"),
                            ("wealth held by the richest 1%", "top1", "{:.0%}"),
                            ("wealth held by the poorer half", "bottom50", "{:.0%}"),
                            ("households with no wealth", "no_wealth", "{:.0%}"),
                            ("check: capital market gap", "capital_gap", "{:+.6f}"),
                            ("check: goods market gap", "goods_gap", "{:+.6f}"),
                            ("check: share at the top of the grid", "at_top", "{:.1e}")]:
        print(f"{label:36s}{'':12s}{fmt.format(s[key]):>14s}")
