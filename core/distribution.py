"""
Exact marginal distribution of one coordinate of a uniformly random point on
the unit sphere S^{d-1} in R^d.

TurboQuant Lemma 1 gives this density as

    f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2),   x in [-1, 1]

This is a (rescaled) symmetric Beta distribution: if U ~ Beta(a, a) with
a = (d-1)/2, then X = 2U - 1 has exactly this density. We work with that
Beta representation because it gives closed-form (incomplete-beta) formulas
for truncated means, which the Lloyd-Max codebook solver needs — no numeric
quadrature required.

Partial first moment identity used by quantizer.py:
    integral_0^x  u * f_Beta(u; a, b) du  =  (a / (a+b)) * I_x(a+1, b)
where I_x is the regularized incomplete beta function, i.e. the CDF of
Beta(a+1, b) at x. With b = a (our symmetric case), a/(a+b) = 1/2.
"""

from scipy.stats import beta as beta_dist


def alpha_for_dim(d: int) -> float:
    return (d - 1) / 2.0


def cdf_U(u, d: int):
    """CDF of U = (X+1)/2 ~ Beta(a, a), a = (d-1)/2."""
    a = alpha_for_dim(d)
    return beta_dist.cdf(u, a, a)


def partial_first_moment_U(p: float, q: float, d: int) -> float:
    """integral_p^q  u * f_U(u) du  for U ~ Beta(a, a)."""
    a = alpha_for_dim(d)
    return 0.5 * (beta_dist.cdf(q, a + 1, a) - beta_dist.cdf(p, a + 1, a))


def conditional_mean_X(lo_x: float, hi_x: float, d: int) -> float:
    """E[X | lo_x <= X <= hi_x] for X with the sphere-coordinate density."""
    lo_u, hi_u = (lo_x + 1) / 2.0, (hi_x + 1) / 2.0
    mass = cdf_U(hi_u, d) - cdf_U(lo_u, d)
    if mass <= 0:
        return (lo_x + hi_x) / 2.0
    first_moment_u = partial_first_moment_U(lo_u, hi_u, d)
    mean_u = first_moment_u / mass
    return 2 * mean_u - 1
