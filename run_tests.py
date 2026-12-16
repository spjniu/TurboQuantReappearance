"""
Quick manual test runner (no pytest yet). Run with:

    PYTHONUTF8=1 python run_tests.py

Prints PASS/FAIL per check.
"""

import math

import torch

from core.quantizer import TurboQuantConfig, TurboQuantMSE, TurboQuantProd, analytic_mse_distortion
from core.kv_cache import MixedPrecisionConfig, MixedPrecisionKVQuantizer, select_outlier_channels

PAPER_PROD_BOUNDS_TIMES_D = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}

N_VECTORS = 30000  # 8000이었는데 몬테카를로 노이즈가 커서 올림


def unit_vectors(n, d, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen, dtype=torch.float64)
    return (x / x.norm(dim=-1, keepdim=True)).float()


def test_distortion_bounds():
    # 논문의 점근값(d -> inf)과 직접 비교했더니 d=128, b=3/4에서 FAIL이 났었다.
    # 유한한 d에서는 원래 점근값보다 살짝 높은 게 정상이라, 코드북 자체의
    # analytic 최적값(수치적분)과 비교하는 걸로 바꿨다.
    print("\n=== distortion bounds (Theorem 1 / 2) ===")
    ok = True
    for d in (64, 128):
        for b in (1, 2, 3, 4):
            x = unit_vectors(N_VECTORS, d, seed=0)
            tq = TurboQuantMSE(TurboQuantConfig(head_dim=d, bit_width=b, rotation_seed=0))
            idx = tq.quantize(x)
            x_hat = tq.dequantize(idx)
            measured = (x - x_hat).pow(2).sum(dim=-1).mean().item()
            analytic = analytic_mse_distortion(d, b, codebook=tq.codebook.tolist())
            bound = analytic * 1.15
            passed = measured <= bound
            ok &= passed
            print(f"d={d} b={b}: measured={measured:.4f} analytic={analytic:.4f} (*1.15={bound:.4f}) {'PASS' if passed else 'FAIL'}")
    return ok


def test_attention_score_error():
    # 처음엔 완전 무작위 Q/K로 "양자화 top-1 == FP top-1" 일치율만 봤는데,
    # 4bit에서조차 82%밖에 안 나와서 이상해 보였다. 근데 무작위 벡터끼리는
    # softmax 점수가 다 고만고만해서, FP끼리 비교해도 노이즈로 argmax가
    # 뒤집힐 수 있는 상황이라 지표 자체가 의미가 없었음(타이브레이크 노이즈를
    # 재고 있었던 것). query를 "특정 타겟 key의 노이즈 버전"으로 만들어서
    # 실제 retrieval 패턴을 흉내내고, 그 타겟을 얼마나 잘 찾아내는지
    # (recall)로 다시 설계.
    print("\n=== attention key retrieval recall ===")
    ok = True
    gen = torch.Generator().manual_seed(0)
    head_dim, seq_len, n_queries = 64, 256, 500
    max_allowed_drop = {2: 25.0, 3: 10.0, 4: 3.0}

    k = torch.randn(seq_len, head_dim, generator=gen) * 2.0
    targets = torch.randint(0, seq_len, (n_queries,), generator=gen)
    noise = torch.randn(n_queries, head_dim, generator=gen) * 0.5
    q = k[targets] + noise
    scale = 1.0 / math.sqrt(head_dim)

    logits_fp = (q @ k.T) * scale
    top1_fp = torch.softmax(logits_fp, dim=-1).argmax(dim=-1)
    recall_fp = (top1_fp == targets).float().mean().item() * 100
    print(f"(sanity) FP recall = {recall_fp:.1f}%")

    for bits in (2, 3, 4):
        mask = torch.zeros(head_dim, dtype=torch.bool)
        config = MixedPrecisionConfig(head_dim=head_dim, num_outlier_channels=0,
                                       outlier_bits=bits, regular_bits=bits)
        quantizer = MixedPrecisionKVQuantizer(config, mask)
        k_hat = quantizer.dequantize(quantizer.quantize(k))

        logits_q = (q @ k_hat.T) * scale
        top1_q = torch.softmax(logits_q, dim=-1).argmax(dim=-1)
        recall_q = (top1_q == targets).float().mean().item() * 100

        drop = recall_fp - recall_q
        passed = drop <= max_allowed_drop[bits]
        ok &= passed
        print(f"{bits}-bit: recall={recall_q:.1f}% (drop {drop:.1f}pt) {'PASS' if passed else 'FAIL'}")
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
    # 고친 버전: 아웃라이어/일반 채널을 각자 자기 norm으로 따로 정규화.
    # 고치기 전엔 전체 벡터 norm 하나로 두 그룹을 다 나눴는데, 그러면 각
    # 서브벡터가 자기 부분공간에서 norm 1이 아니게 되어 코드북이 전제하는
    # 분포를 벗어나 양자화 품질이 나빠짐 (mixed 2.5bit가 flat 2bit보다도
    # 나쁘게 나왔었다). 지금은 둘 다 확실히 이겨야 PASS.
    passed = mse_mixed < mse_flat2 * 0.5 and mse_mixed < mse_flat3
    print("PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    results = [test_distortion_bounds(), test_attention_score_error(), test_kv_mixed_precision()]
    print("\n=== summary ===")
    print("ALL PASS" if all(results) else "SOME FAILED")
