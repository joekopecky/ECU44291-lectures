"""Expectations as integrals: Monte Carlo and Gauss-Hermite quadrature. Week 6 of ECU44291."""
import numpy as np


def monte_carlo_expectation(h, draw, N, rng):
    """E[h(X)] by averaging h over N draws. draw(rng, N) returns the sample.

    Returns (estimate, standard error). The error shrinks like 1/sqrt(N):
    ten times the draws buys one more decimal place, not three.
    """
    x = draw(rng, N)
    hx = h(x)
    return hx.mean(), hx.std(ddof=1) / np.sqrt(N)


def gauss_hermite(n):
    """Nodes and weights for integrals of the form int e^{-x^2} f(x) dx."""
    return np.polynomial.hermite.hermgauss(n)


def gauss_hermite_expectation(h, mu, sigma, n=10):
    """E[h(X)] for X ~ N(mu, sigma^2) with n nodes.

    Change of variables X = mu + sqrt(2) sigma x turns the normal density
    into e^{-x^2}/sqrt(pi), so E[h(X)] = (1/sqrt(pi)) sum_i w_i h(mu + sqrt(2) sigma x_i).
    Exact for polynomials of degree up to 2n - 1; excellent for smooth h.
    """
    x, w = gauss_hermite(n)
    return (w * h(mu + np.sqrt(2.0) * sigma * x)).sum() / np.sqrt(np.pi)


def rectangle_rule(f, a, b, n):
    """The simplest quadrature: n rectangles of width h. Error of order h."""
    h = (b - a) / n
    x = a + h * (np.arange(n) + 0.5)
    return h * f(x).sum()
