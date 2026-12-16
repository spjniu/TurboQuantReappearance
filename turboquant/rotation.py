"""
Random orthogonal rotation (Haar-random on O(d)).

TurboQuant (Zandieh et al., arXiv:2504.19874, Sec. 2) samples the rotation
matrix Pi via a QR decomposition of a d x d matrix with i.i.d. N(0,1)
entries, but the paper never mentions that a *raw* QR decomposition is NOT
Haar-distributed: the sign of each column of Q is tied to the sign of the
corresponding diagonal entry of R, which biases Q away from uniform over
the orthogonal group. We apply the standard correction (Mezzadri 2007,
"How to generate random matrices from the classical compact groups"):
multiply each column of Q by sign(diag(R)).

This matters for the theory: Lemma 1 (coordinate marginal distribution)
assumes Pi is drawn uniformly (Haar) from O(d). An uncorrected QR rotation
is not reflection-symmetric and would skew that marginal.
"""

import torch


def random_orthogonal_matrix(
    d: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a d x d matrix uniformly from O(d) (Haar measure)."""
    a = torch.randn(d, d, device=device, dtype=dtype, generator=generator)
    q, r = torch.linalg.qr(a)
    diag_sign = torch.sign(torch.diagonal(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    return q
