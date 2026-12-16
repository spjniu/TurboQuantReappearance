"""
TurboQuant scalar quantizer (Zandieh et al., arXiv:2504.19874, Algorithms 1 & 2).

Implements:
  - lloyd_max_codebook: solves Eq. (4) of the paper (1-D optimal scalar
    quantizer for the sphere-coordinate density f_X) via Lloyd-Max iteration,
    using the exact Beta-distribution moments in distribution.py.
  - TurboQuantMSE: Algorithm 1. Random rotation + per-coordinate optimal
    scalar quantization. Minimizes MSE distortion, but is BIASED for
    inner-product estimation.
  - TurboQuantProd: Algorithm 2. Runs TurboQuantMSE at (b-1) bits, then
    corrects the residual with a 1-bit QJL sketch so the inner-product
    estimate is unbiased (Theorem 2).

Inputs to quantize() are assumed unit-norm (||x|| = 1), per the paper's
sphere setup. Callers with arbitrary vectors (e.g. KV cache rows) must
split off the L2 norm themselves and store it alongside the quantized
direction, in full precision — see kv_cache.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .distribution import conditional_mean_X
from .rotation import random_orthogonal_matrix


def lloyd_max_codebook(d: int, bit_width: int, n_iter: int = 200, tol: float = 1e-12) -> list[float]:
    """
    Solve Eq. (4): the 1-D optimal (MSE-minimizing) scalar quantizer for the
    sphere-coordinate density f_X on [-1, 1], with 2**bit_width levels.

    Returns sorted centroids. Boundaries are implicit: midpoints between
    adjacent centroids, with the interval closed by -1 and +1.
    """
    k = 2 ** bit_width
    # Initialize centroids evenly spaced in (-1, 1) — avoids the degenerate
    # all-centroids-equal fixed point that a zero/constant init would hit.
    centroids = [(-1.0 + (2.0 * i + 1.0) / k) for i in range(k)]

    for _ in range(n_iter):
        centroids = sorted(centroids)
        boundaries = [-1.0] + [
            (centroids[i] + centroids[i + 1]) / 2.0 for i in range(k - 1)
        ] + [1.0]

        new_centroids = [
            conditional_mean_X(boundaries[i], boundaries[i + 1], d) for i in range(k)
        ]

        shift = max(abs(a - b) for a, b in zip(centroids, new_centroids))
        centroids = new_centroids
        if shift < tol:
            break

    return sorted(centroids)


def analytic_mse_distortion(d: int, bit_width: int, codebook: list[float] | None = None) -> float:
    """
    Exact (quadrature, not Monte Carlo) value of D_mse = d * C(f_X, b) for a
    given codebook — defaults to solving for the optimal one via
    lloyd_max_codebook if none is given. Used to validate that our
    quantizer actually achieves near-Lloyd-Max-optimal distortion, as
    opposed to fuzzily matching the paper's asymptotic (d -> inf) "refined"
    bound values, which a finite, moderate d can legitimately exceed by a
    small margin.
    """
    from scipy import integrate

    from .distribution import alpha_for_dim
    from scipy.stats import beta as beta_dist

    if codebook is None:
        codebook = lloyd_max_codebook(d, bit_width)
    codebook = sorted(codebook)
    k = len(codebook)
    boundaries = [-1.0] + [
        (codebook[i] + codebook[i + 1]) / 2.0 for i in range(k - 1)
    ] + [1.0]

    a = alpha_for_dim(d)

    def f_x(x):
        u = (x + 1) / 2.0
        return 0.5 * beta_dist.pdf(u, a, a)

    total = 0.0
    for i, c in enumerate(codebook):
        lo, hi = boundaries[i], boundaries[i + 1]
        val, _ = integrate.quad(lambda x, c=c: (x - c) ** 2 * f_x(x), lo, hi, limit=200)
        total += val
    return d * total


def _nearest_centroid_indices(y: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """y: (..., d). codebook: (k,). Returns int64 indices of nearest centroid per element."""
    # (..., d, 1) - (k,) -> (..., d, k); argmin over k.
    dist = (y.unsqueeze(-1) - codebook).abs()
    return dist.argmin(dim=-1)


@dataclass
class TurboQuantConfig:
    head_dim: int
    bit_width: int
    device: torch.device | None = None
    dtype: torch.dtype = torch.float32
    rotation_seed: int | None = None


class TurboQuantMSE:
    """Algorithm 1: random rotation + per-coordinate optimal scalar quantizer."""

    def __init__(self, config: TurboQuantConfig):
        self.config = config
        d, b = config.head_dim, config.bit_width

        gen = None
        if config.rotation_seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(config.rotation_seed)

        # Build the rotation in float64 for numerical fidelity, then cast.
        pi64 = random_orthogonal_matrix(d, device="cpu", dtype=torch.float64, generator=gen)
        self.rotation = pi64.to(device=config.device, dtype=config.dtype)

        codebook_vals = lloyd_max_codebook(d, b)
        self.codebook = torch.tensor(codebook_vals, device=config.device, dtype=config.dtype)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """y = Pi @ x, batched over leading dims. x: (..., d)."""
        return x @ self.rotation.T

    def unrotate(self, y: torch.Tensor) -> torch.Tensor:
        """x = Pi.T @ y, batched over leading dims. y: (..., d)."""
        return y @ self.rotation

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d) unit-norm vectors. Returns int64 codebook indices, shape (..., d)."""
        y = self.rotate(x)
        return _nearest_centroid_indices(y, self.codebook)

    def dequantize(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (..., d) int64. Returns reconstructed (..., d) vectors."""
        y_hat = self.codebook[idx]
        return self.unrotate(y_hat)


class TurboQuantProd:
    """
    Algorithm 2: (b-1)-bit TurboQuantMSE + 1-bit QJL residual correction.
    Produces an unbiased estimator of <y, x> for arbitrary y (Theorem 2),
    at the cost of 1 extra bit per coordinate plus one float32 residual norm.
    """

    def __init__(self, config: TurboQuantConfig):
        if config.bit_width < 1:
            raise ValueError("TurboQuantProd needs bit_width >= 1 (uses b-1 MSE bits)")
        self.config = config
        d = config.head_dim

        mse_seed = config.rotation_seed
        self.mse = TurboQuantMSE(TurboQuantConfig(
            head_dim=d, bit_width=config.bit_width - 1,
            device=config.device, dtype=config.dtype,
            rotation_seed=mse_seed,
        ))

        sjl_seed = None if mse_seed is None else mse_seed + 1
        gen = None
        if sjl_seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(sjl_seed)
        s64 = torch.randn(d, d, device="cpu", dtype=torch.float64, generator=gen)
        self.sjl = s64.to(device=config.device, dtype=config.dtype)

        self._scale = math.sqrt(math.pi / 2.0) / d

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mse_idx, qjl_signs, residual_norm)."""
        idx = self.mse.quantize(x)
        x_hat_mse = self.mse.dequantize(idx)
        r = x - x_hat_mse
        gamma = r.norm(dim=-1, keepdim=False)

        sr = r @ self.sjl.T  # S @ r, batched
        qjl = torch.sign(sr)
        qjl = torch.where(qjl == 0, torch.ones_like(qjl), qjl)
        return idx, qjl, gamma

    def dequantize(self, idx: torch.Tensor, qjl: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        x_hat_mse = self.mse.dequantize(idx)
        correction = (qjl @ self.sjl) * (self._scale * gamma).unsqueeze(-1)
        return x_hat_mse + correction
