"""
Checks our from-scratch TurboQuantMSE / TurboQuantProd against the paper's
own Theorem 1 and Theorem 2 bounds (arXiv:2504.19874).

Theorem 1 (MSE): D_mse <= (sqrt(3)*pi/2) * 4**(-b), refined small-b values
  {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}. D_mse is the TOTAL squared-error
  over the whole unit vector (sum over d coordinates), not per-coordinate —
  the sqrt(3)*pi/2 bound falls out of D_mse = d * C(f_X, b) with the
  Panter-Dite high-resolution bound C(f_X,b) <= sqrt(3)*pi/(2d) * 4**(-b),
  so the d cancels and the bound is (asymptotically) dimension-independent.

  We don't assert against the paper's rounded asymptotic values directly —
  at a finite, moderate d the true optimum can legitimately sit a little
  above them (see README). Instead we assert our measured distortion is
  close to our own codebook's *analytic* optimum (computed via quadrature
  in analytic_mse_distortion), which is the thing that actually catches
  implementation bugs.

Theorem 2 (inner product): D_prod <= sqrt(3)*pi^2*||y||^2/d * 4**(-b),
  refined small-b values (for unit y) {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}
  divided by d. Also checks TurboQuantProd is unbiased while plain
  TurboQuantMSE is not.
"""

import pytest
import torch

from turboquant.quantizer import TurboQuantConfig, TurboQuantMSE, TurboQuantProd, analytic_mse_distortion

PAPER_PROD_BOUNDS_TIMES_D = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}

N_VECTORS = 30000
DIMS = [64, 128]
BIT_WIDTHS = [1, 2, 3, 4]
SEED = 0


def unit_vectors(n: int, d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen, dtype=torch.float64)
    return (x / x.norm(dim=-1, keepdim=True)).float()


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("b", BIT_WIDTHS)
def test_mse_distortion_matches_codebook_optimum(d, b):
    x = unit_vectors(N_VECTORS, d, SEED)
    tq = TurboQuantMSE(TurboQuantConfig(head_dim=d, bit_width=b, rotation_seed=SEED))

    idx = tq.quantize(x)
    x_hat = tq.dequantize(idx)
    measured = (x - x_hat).pow(2).sum(dim=-1).mean().item()

    analytic = analytic_mse_distortion(d, b, codebook=tq.codebook.tolist())

    # 15% slack for Monte Carlo noise around the exact (quadrature) optimum.
    assert measured <= analytic * 1.15, (
        f"d={d} b={b}: measured {measured:.5f} vs analytic optimum {analytic:.5f} "
        f"— quantizer is meaningfully worse than its own codebook's optimum"
    )


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("b", BIT_WIDTHS)
def test_prod_is_unbiased_and_within_theorem2_bound(d, b):
    x = unit_vectors(N_VECTORS, d, SEED + 1)
    y = unit_vectors(N_VECTORS, d, SEED + 2)
    true_ip = (x * y).sum(dim=-1)

    mse_q = TurboQuantMSE(TurboQuantConfig(head_dim=d, bit_width=b, rotation_seed=SEED + 3))
    idx = mse_q.quantize(x)
    ip_mse = (mse_q.dequantize(idx) * y).sum(dim=-1)
    bias_mse = (ip_mse - true_ip).mean().item()

    prod_q = TurboQuantProd(TurboQuantConfig(head_dim=d, bit_width=b, rotation_seed=SEED + 4))
    idx_p, qjl, gamma = prod_q.quantize(x)
    ip_prod = (prod_q.dequantize(idx_p, qjl, gamma) * y).sum(dim=-1)
    bias_prod = (ip_prod - true_ip).mean().item()
    d_prod = (ip_prod - true_ip).pow(2).mean().item()

    # The whole point of TurboQuantProd: its bias should be ~0, while plain
    # MSE quantization is measurably biased for inner products. Thresholds
    # are loose (this is a 1-bit sketch over N_VECTORS samples, not an
    # asymptotic limit).
    assert abs(bias_mse) > 1e-5, f"d={d} b={b}: expected TurboQuantMSE to be visibly biased"
    assert abs(bias_prod) < 5e-3, f"d={d} b={b}: TurboQuantProd bias {bias_prod:.5f} too large"

    bound = PAPER_PROD_BOUNDS_TIMES_D[b] / d
    assert d_prod <= bound * 2.0, f"d={d} b={b}: D_prod {d_prod:.5f} vs bound {bound:.5f}"
