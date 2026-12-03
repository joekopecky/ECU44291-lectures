"""Finite Markov chains and the discretisation of an AR(1). Week 6 of ECU44291."""
import numpy as np
from scipy.stats import norm


def simulate_chain(P, x0, T, rng):
    """A path of T+1 state indices from a transition matrix P, starting at index x0.

    Inverse-CDF sampling: draw u uniform, take the first state whose
    cumulative probability exceeds u.
    """
    cum = np.cumsum(P, axis=1)
    path = np.empty(T + 1, dtype=int)
    path[0] = x0
    u = rng.random(T)
    for t in range(T):
        path[t + 1] = np.searchsorted(cum[path[t]], u[t])
    return path


def distribution_dynamics(P, psi0, T):
    """psi_{t+1} = psi_t P for T steps; returns the (T+1) by n array of distributions."""
    out = np.empty((T + 1, len(psi0)))
    out[0] = psi0
    for t in range(T):
        out[t + 1] = out[t] @ P
    return out


def stationary_distribution(P):
    """psi with psi = psi P and sum psi = 1, by solving the linear system."""
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    psi, *_ = np.linalg.lstsq(A, b, rcond=None)
    return psi


def tauchen(n, rho, sigma, m=3.0, mu=0.0):
    """Tauchen (1986): a grid and a transition matrix approximating z' = mu + rho (z - mu) + eps, eps ~ N(0, sigma^2).

    Grid: n points spanning m unconditional standard deviations around mu.
    Row i assigns to column j the probability that z' lands nearest z_j.
    """
    sd_z = sigma / np.sqrt(1 - rho**2)
    z = np.linspace(mu - m * sd_z, mu + m * sd_z, n)
    step = z[1] - z[0]
    P = np.empty((n, n))
    for i in range(n):
        mean = mu + rho * (z[i] - mu)
        P[i, 0] = norm.cdf((z[0] - mean + step / 2) / sigma)
        P[i, -1] = 1 - norm.cdf((z[-1] - mean - step / 2) / sigma)
        for j in range(1, n - 1):
            P[i, j] = norm.cdf((z[j] - mean + step / 2) / sigma) - norm.cdf((z[j] - mean - step / 2) / sigma)
    return z, P


def rouwenhorst(n, rho, sigma, mu=0.0):
    """Rouwenhorst (1995): matches the AR(1)'s conditional and unconditional moments exactly; better than Tauchen at high rho."""
    p = (1 + rho) / 2
    P = np.array([[p, 1 - p], [1 - p, p]])
    for k in range(3, n + 1):
        Pn = np.zeros((k, k))
        Pn[:-1, :-1] += p * P
        Pn[:-1, 1:] += (1 - p) * P
        Pn[1:, :-1] += (1 - p) * P
        Pn[1:, 1:] += p * P
        Pn[1:-1] /= 2
        P = Pn
    sd_z = sigma / np.sqrt(1 - rho**2)
    z = np.linspace(mu - sd_z * np.sqrt(n - 1), mu + sd_z * np.sqrt(n - 1), n)
    return z, P


def chain_moments(z, P):
    """Unconditional mean and variance of the chain under its stationary distribution, and the first autocorrelation."""
    psi = stationary_distribution(P)
    mean = psi @ z
    var = psi @ (z - mean) ** 2
    Ez_next = P @ z
    cov = psi @ ((z - mean) * (Ez_next - mean))
    return mean, var, cov / var
