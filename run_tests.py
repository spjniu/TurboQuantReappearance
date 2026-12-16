"""
Quick manual test runner (no pytest yet). Run with:

    PYTHONUTF8=1 python run_tests.py

Prints PASS/FAIL per check.
"""

import math

import torch

from core.quantizer import TurboQuantConfig, TurboQuantMSE, TurboQuantProd
from core.kv_cache import MixedPrecisionConfig, MixedPrecisionKVQuantizer, select_outlier_channels

PAPER_MSE_BOUNDS = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
PAPER_PROD_BOUNDS_TIMES_D = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}

N_VECTORS = 8000


def unit_vectors(n, d, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen, dtype=torch.float64)
    return (x / x.norm(dim=-1, keepdim=True)).float()


def test_distortion_bounds():
    print("\n=== distortion bounds (Theorem 1 / 2) ===")
    ok = True
    for d in (64, 128):
        for b in (1, 2, 3, 4):
            x = unit_vectors(N_VECTORS, d, seed=0)
            tq = TurboQuantMSE(TurboQuantConfig(head_dim=d, bit_width=b, rotation_seed=0))
            idx = tq.quantize(x)
            x_hat = tq.dequantize(idx)
            measured = (x - x_hat).pow(2).sum(dim=-1).mean().item()
            bound = PAPER_MSE_BOUNDS[b] * 1.25
            passed = measured <= bound
            ok &= passed
            print(f"d={d} b={b}: measured={measured:.4f} bound(paper*1.25)={bound:.4f} {'PASS' if passed else 'FAIL'}")
    return ok


def test_attention_score_error():
    print("\n=== attention score top-1 agreement ===")
    ok = True
    gen = torch.Generator().manual_seed(0)
    head_dim, seq_len, n_queries = 64, 256, 500
    for bits in (2, 3, 4):
        k = torch.randn(seq_len, head_dim, generator=gen)
        q = torch.randn(n_queries, head_dim, generator=gen)
        scale = 1.0 / math.sqrt(head_dim)

        logits_fp = (q @ k.T) * scale
        top1_fp = torch.softmax(logits_fp, dim=-1).argmax(dim=-1)

        mask = torch.zeros(head_dim, dtype=torch.bool)
        config = MixedPrecisionConfig(head_dim=head_dim, num_outlier_channels=0,
                                       outlier_bits=bits, regular_bits=bits)
        quantizer = MixedPrecisionKVQuantizer(config, mask)
        k_hat = quantizer.dequantize(quantizer.quantize(k))

        logits_q = (q @ k_hat.T) * scale
        top1_q = torch.softmax(logits_q, dim=-1).argmax(dim=-1)

        match_rate = (top1_q == top1_fp).float().mean().item() * 100
        passed = match_rate > 90.0
        ok &= passed
        print(f"{bits}-bit: top1 match={match_rate:.1f}% {'PASS' if passed else 'FAIL'}")
    return ok


def test_kv_mixed_precision():
    print("\n=== KV mixed precision (outlier channels) ===")
    head_dim, n_outlier, n_vectors = 128, 32, 4000
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(n_vectors, head_dim, generator=gen)
    x[:, :n_outlier] *= 10.0
    direction = x / x.norm(dim=-1, keepdim=True)
    mask = select_outlier_channels(x, n_outlier)

    def flat_mse(bit_width):
        q = TurboQuantMSE(TurboQuantConfig(head_dim=head_dim, bit_width=bit_width, rotation_seed=0))
        x_hat = q.unrotate(q.codebook[q.quantize(direction)]) * x.norm(dim=-1, keepdim=True)
        return (x - x_hat).pow(2).sum(dim=-1).mean().item()

    mse_flat2 = flat_mse(2)
    mse_flat3 = flat_mse(3)

    config = MixedPrecisionConfig(head_dim=head_dim, num_outlier_channels=n_outlier,
                                   outlier_bits=4, regular_bits=2)
    mixer = MixedPrecisionKVQuantizer(config, mask)
    x_hat = mixer.dequantize(mixer.quantize(x))
    mse_mixed = (x - x_hat).pow(2).sum(dim=-1).mean().item()

    print(f"flat 2-bit MSE = {mse_flat2:.2f}")
    print(f"flat 3-bit MSE = {mse_flat3:.2f}")
    print(f"mixed 2.5-bit MSE = {mse_mixed:.2f}")
    passed = mse_mixed < mse_flat2
    print("PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    results = [test_distortion_bounds(), test_attention_score_error(), test_kv_mixed_precision()]
    print("\n=== summary ===")
    print("ALL PASS" if all(results) else "SOME FAILED")
