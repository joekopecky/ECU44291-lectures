"""A policy experiment in the heterogeneous-agent economy: sharing income within each age.

Lecture 11 of ECU44291. The policy: tax every worker's earnings at the rate t, and hand the revenue back in
equal amounts to all workers of the same age. A worker who earns x times the average for its age ends up
with (1 - t) * x + t times the average.

With one household per age, x = 1 for everyone: each pays in exactly what it gets back, and nothing changes.
With income risk the lucky pay in more than they get back and the unlucky get back more than they pay.

Who is better off with the policy? Three answers. Each is a consumption equivalent: the percentage change
in consumption, at every age and in every state, that makes a household in the economy without the policy
as well off as in the economy with it. Positive means the policy is better.
  - by the productivity state a household is born into: from V at the first age, with no assets;
  - on average over newborns, before the first draw;
  - with hindsight: the same simulated lives followed through both economies, by tenth of lifetime earnings.
These compare steady states. Households alive when the policy starts are not in the comparison.

Run: python redistribution_experiment.py     (about half a minute)
"""
import numpy as np

import het_agents_demo as ha     # also puts src/ on the path
import household_risk as hr
from markov import tauchen

T = 0.2                          # the share of earnings that is pooled
N_LIVES, SEED = 20_000, 2026


def shared(z, P, t):
    """The productivity grid after the policy: relative income x becomes (1 - t) * x + t. P is unchanged."""
    x = np.exp(z) / (hr.stationary(P) @ np.exp(z))
    return np.log((1 - t) * x + t)


def consumption_equivalent(V_new, V_base, sigma):
    """With CRRA utility, scaling consumption by (1 + lam) scales lifetime utility by (1 + lam)^(1 - sigma)."""
    return (V_new / V_base) ** (1 / (1 - sigma)) - 1


def newborn_values(sol, P):
    """V at the first age with no assets: one number per first productivity state, and their average."""
    V0 = sol["V"][0, 0, :]
    return V0, hr.stationary(P) @ V0


def realised_utility(hh, p, P):
    """Lifetime utility of N_LIVES simulated lives, and the productivity states they passed through.

    The seed fixes every household's luck, so the same lives can be followed through two economies.
    """
    _, cons, zs = hr.simulate_lives(hh["sol"], hh["hp"], P, N_LIVES, np.random.default_rng(SEED))
    U = (p["beta"] ** np.arange(p["J"]) * hr.utility(cons, p["sigma"])).sum(axis=1)
    return U, zs


def lifetime_earnings(zs, z, P, p):
    """Average earnings before the policy over a working life, relative to the population average."""
    x = np.exp(z) / (hr.stationary(P) @ np.exp(z))
    e = hr.efficiency_profile(p["J"], p["J_R"])
    return (e[None, :] * x[zs]).sum(axis=1) / p["J_R"]


def by_tenth(earnings, U_new, U_base, sigma):
    """The consumption equivalent of the average realised utility in each tenth of lifetime earnings."""
    edges = np.quantile(earnings, np.linspace(0, 1, 11))
    tenth = np.clip(np.searchsorted(edges, earnings, side="right") - 1, 0, 9)
    return np.array([consumption_equivalent(U_new[tenth == d].mean(), U_base[tenth == d].mean(), sigma)
                     for d in range(10)])


if __name__ == "__main__":
    p = hr.params()
    sigma = p["sigma"]
    z, P = tauchen(15, 0.9, 0.2)
    psi = hr.stationary(P)
    x = np.exp(z) / (psi @ np.exp(z))
    z_shared = shared(z, P, T)

    print(f"solving the economy without the policy, then with t = {T}")
    base, new = ha.solve_economy(p, z, P), ha.solve_economy(p, z_shared, P)
    s_base, s_new = ha.summary(base), ha.summary(new)
    print(f"\n{'':34s}{'no policy':>12s}{f't = {T}':>12s}")
    for label, key, fmt in [("capital K", "K", "{:.3f}"), ("interest rate r", "r", "{:.2%}"), ("wage w", "w", "{:.3f}"),
                            ("Gini of wealth", "gini", "{:.2f}"), ("households with no wealth", "no_wealth", "{:.0%}"),
                            ("check: goods market gap", "goods_gap", "{:+.6f}")]:
        print(f"{label:34s}{fmt.format(s_base[key]):>12s}{fmt.format(s_new[key]):>12s}")

    # a household born into each economy
    V_base, EV_base = newborn_values(base["sol"], P)
    V_new, EV_new = newborn_values(new["sol"], P)
    lam = consumption_equivalent(V_new, V_base, sigma)
    print("\nborn into the economy with the policy: consumption equivalent")
    print("   one household per age (no risk)        +0.0%   (everyone pays in what it gets back)")
    print(f"   income risk, average newborn           {consumption_equivalent(EV_new, EV_base, sigma):+.1%}")
    for k in (0, 3, 7, 11, 14):
        print(f"   first income {x[k]:.2f} of the average      {lam[k]:+.1%}")
    print(f"   share of newborns who gain             {psi[lam > 0].sum():.0%}")

    # the same policy at the old prices: the household's side alone
    old = hr.solve_household_risk(dict(p, R=1 + base["r"], w=base["w"], tau=base["tau"]), z_shared, P)
    print(f"\nat the old prices, average newborn        {consumption_equivalent(newborn_values(old, P)[1], EV_base, sigma):+.1%}")

    # with hindsight: the same lives in both economies
    U_base, zs = realised_utility(base, p, P)
    U_new, _ = realised_utility(new, p, P)
    earnings = lifetime_earnings(zs, z, P, p)
    print("\nwith hindsight, by tenth of lifetime earnings (poorest first)")
    print("   " + "  ".join(f"{v:+.1%}" for v in by_tenth(earnings, U_new, U_base, sigma)))
    print(f"   share of the {N_LIVES} lives that are better off with the policy: "
          f"{np.mean(consumption_equivalent(U_new, U_base, sigma) > 0):.0%}")
