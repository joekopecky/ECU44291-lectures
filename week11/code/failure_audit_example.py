"""A failure audit, worked on Lecture 10's household with income risk.

    python failure_audit_example.py

The condition pushed: the top of the asset grid. The household cannot hold more than the last grid point,
so a grid that ends too low holds the richest households down. The audit lowers the top until the
results move, shows where that starts, and says over what range the results are safe.

Nothing else changes between runs: the grid points below the top are the same in every run (the grid is
c * i**2, cut off after m points), the income process is the same, and the simulated lives use the same seed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import household_risk as hr          # noqa: E402  (Lecture 10's solver, unchanged)
from markov import tauchen          # noqa: E402

BASE_POINTS, BASE_TOP = 400, 60.0                   # Lecture 10's grid: 400 points to 60, squared spacing
SPACING = BASE_TOP / (BASE_POINTS - 1) ** 2         # grid point i is SPACING * i**2


def run(points, sigma_eps, n_lives=10_000, seed=2026):
    """Solve and simulate with the grid cut off after `points` points. Returns the numbers the audit reports."""
    top = SPACING * (points - 1) ** 2
    p = hr.params(a_max=top, n_a=points)
    z, P = tauchen(15, 0.9, sigma_eps)
    sol = hr.solve_household_risk(p, z, P)
    assets, cons, _ = hr.simulate_lives(sol, p, P, n_lives, np.random.default_rng(seed))
    at_retirement = assets[:, p["J_R"]]
    value = hr.stationary(P) @ sol["V"][0, 0, :]
    return dict(top=top,
                mean_retirement=at_retirement.mean(),
                p99_retirement=np.percentile(at_retirement, 99),
                richest=assets.max(),
                share_at_top=(assets >= top - 1e-9).any(axis=1).mean(),
                value=value)


def audit(sigma_eps, points_list):
    rows = [run(m, sigma_eps) for m in points_list]
    print(f"\nsigma_eps = {sigma_eps}")
    print(" grid top   mean assets at retirement   99th percentile   richest   share of lives at the top   E V_1")
    for r in rows:
        print(f" {r['top']:7.1f}   {r['mean_retirement']:12.3f}              {r['p99_retirement']:8.2f}        "
              f"{r['richest']:6.2f}    {r['share_at_top']:10.4f}             {r['value']:8.3f}")
    return rows


POINTS = (130, 163, 200, 231, 258, 283, 326, 365, 400, 462)      # tops of about 6 to 80


if __name__ == "__main__":
    rows = audit(0.2, POINTS)
    import matplotlib.pyplot as plt

    tops = [r["top"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    ax1.plot(tops, [r["mean_retirement"] for r in rows], "o-")
    ax1.set_xlabel("top of the asset grid")
    ax1.set_ylabel("mean assets at retirement")
    ax2.plot(tops, [100 * r["share_at_top"] for r in rows], "o-")
    ax2.set_xlabel("top of the asset grid")
    ax2.set_ylabel("lives that reach the top (%)")
    fig.tight_layout()
    plt.show()
