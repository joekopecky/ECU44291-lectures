"""A second policy experiment in the heterogeneous-agent economy: a smaller pension.

Not the experiment in the lecture (that is redistribution_experiment.py). Here households that differ change
the answer very little: the smaller pension is better for every newborn, with or without income risk.

Lecture 11 of ECU44291. The economy of het_agents_demo.py at two replacement rates: 40% (the lecture's
economy) and 20%. Every retiree receives repl * w, whatever its history; workers pay a share tau of their
earnings, set so that the pension budget balances.

Who is better off in the economy with the smaller pension? Three answers. Each is a consumption equivalent:
the percentage change in consumption, at every age and in every state, that makes a household in the 40%
economy as well off as in the 20% economy. Positive means the smaller pension is better.
  - by the productivity state a household is born into: from V at the first age, with no assets;
  - on average over newborns, before the first draw;
  - with hindsight: the same simulated lives followed through both economies, by tenth of lifetime earnings.
These compare steady states. Households alive when the pension changes are not in the comparison.

Run: python pension_experiment.py     (about a minute)
"""
import numpy as np

import het_agents_demo as ha     # also puts src/ on the path
import household_risk as hr
from markov import tauchen
# the welfare measures are the ones written for the lecture's experiment
from redistribution_experiment import (N_LIVES, by_tenth, consumption_equivalent, lifetime_earnings,
                                       newborn_values, realised_utility)

GRID = dict(a_max=100.0, n_a=516)     # wider than the lecture's grid: with a smaller pension households save more

# The same reform with no income risk (Lecture 7's economy, from its own solver; see het_agents_demo.py).
NO_RISK = dict(newborn=0.093, old_prices=0.064)


if __name__ == "__main__":
    z, P = tauchen(15, 0.9, 0.2)
    p_base, p_new = hr.params(repl=0.4, **GRID), hr.params(repl=0.2, **GRID)
    sigma = p_base["sigma"]
    print("solving the economy with repl = 0.4, then with repl = 0.2")
    base, new = ha.solve_economy(p_base, z, P), ha.solve_economy(p_new, z, P)
    s_base, s_new = ha.summary(base), ha.summary(new)

    print(f"\n{'':34s}{'repl = 0.4':>12s}{'repl = 0.2':>12s}")
    print(f"{'contribution rate tau':34s}{base['tau']:>12.1%}{new['tau']:>12.1%}")
    for label, key, fmt in [("capital K", "K", "{:.3f}"), ("interest rate r", "r", "{:.2%}"), ("wage w", "w", "{:.3f}"),
                            ("Gini of wealth", "gini", "{:.2f}"), ("check: goods market gap", "goods_gap", "{:+.6f}"),
                            ("check: share at the top of the grid", "at_top", "{:.1e}")]:
        print(f"{label:34s}{fmt.format(s_base[key]):>12s}{fmt.format(s_new[key]):>12s}")

    # a household born into each economy
    V_base, EV_base = newborn_values(base["sol"], P)
    V_new, EV_new = newborn_values(new["sol"], P)
    lam = consumption_equivalent(V_new, V_base, sigma)
    print("\nborn into the economy with the smaller pension: consumption equivalent")
    print(f"   no income risk (Lecture 7's economy)   {NO_RISK['newborn']:+.1%}")
    print(f"   income risk, average newborn           {consumption_equivalent(EV_new, EV_base, sigma):+.1%}")
    print(f"   born in the lowest state               {lam[0]:+.1%}")
    print(f"   born in the middle state               {lam[len(z) // 2]:+.1%}")
    print(f"   born in the highest state              {lam[-1]:+.1%}")

    # the same change at the old prices: the household's side alone
    old_prices = hr.solve_household_risk(dict(p_new, R=1 + base["r"], w=base["w"], tau=new["tau"]), z, P)
    print("\nthe smaller pension at the old prices (r and w as with repl = 0.4)")
    print(f"   no income risk                         {NO_RISK['old_prices']:+.1%}")
    print(f"   income risk, average newborn           "
          f"{consumption_equivalent(newborn_values(old_prices, P)[1], EV_base, sigma):+.1%}")

    # with hindsight: the same lives in both economies
    U_base, zs = realised_utility(base, p_base, P)
    U_new, _ = realised_utility(new, p_new, P)
    earnings = lifetime_earnings(zs, z, P, p_base)
    print("\nwith hindsight, by tenth of lifetime earnings (poorest first)")
    print("   " + "  ".join(f"{x:+.1%}" for x in by_tenth(earnings, U_new, U_base, sigma)))
    print(f"   share of the {N_LIVES} lives that are better off with the smaller pension: "
          f"{np.mean(consumption_equivalent(U_new, U_base, sigma) > 0):.0%}")
