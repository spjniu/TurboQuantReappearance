"""
Attention-score error test: quantizing K (keys) with TurboQuantMSE
shouldn't break the thing attention actually does — retrieve the right key.

For each query we pick a target key and build the query as a noisy copy of
it (simulating a real retrieval/induction-head pattern, where one key is
genuinely the right answer and should dominate softmax). We check RECALL —
does the model still attend to the correct target — under full precision
vs. quantized K, rather than comparing quantized top-1 to full-precision
top-1 directly (with fully random, uncorrelated K, too many softmax scores
sit nearly tied for that comparison to mean anything — see README).
"""

import math

import pytest
import torch

from turboquant.kv_cache import MixedPrecisionConfig, MixedPrecisionKVQuantizer

HEAD_DIM = 64
SEQ_LEN = 256
N_QUERIES = 500
QUERY_NOISE_STD = 0.5  # relative to key scale; makes retrieval nontrivial but solvable
SEED = 0

MAX_ALLOWED_RECALL_DROP = {2: 25.0, 3: 10.0, 4: 3.0}


@pytest.fixture(scope="module")
def retrieval_scenario():
    gen = torch.Generator().manual_seed(SEED)
    k = torch.randn(SEQ_LEN, HEAD_DIM, generator=gen) * 2.0  # realistic (non-unit) scale

    targets = torch.randint(0, SEQ_LEN, (N_QUERIES,), generator=gen)
    noise = torch.randn(N_QUERIES, HEAD_DIM, generator=gen) * QUERY_NOISE_STD
    q = k[targets] + noise

    scale = 1.0 / math.sqrt(HEAD_DIM)
    logits_fp = (q @ k.T) * scale
    top1_fp = torch.softmax(logits_fp, dim=-1).argmax(dim=-1)
    recall_fp = (top1_fp == targets).float().mean().item() * 100

    assert recall_fp > 95.0, "sanity check: full-precision retrieval should be near-perfect"

    return {"k": k, "q": q, "targets": targets, "scale": scale, "recall_fp": recall_fp}


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_quantized_key_retrieval_recall(retrieval_scenario, bits):
    k, q, targets, scale, recall_fp = (
        retrieval_scenario["k"], retrieval_scenario["q"],
        retrieval_scenario["targets"], retrieval_scenario["scale"],
        retrieval_scenario["recall_fp"],
    )

    mask = torch.zeros(HEAD_DIM, dtype=torch.bool)  # no outliers: isolate the base quantizer
    config = MixedPrecisionConfig(head_dim=HEAD_DIM, num_outlier_channels=0,
                                   outlier_bits=bits, regular_bits=bits)
    quantizer = MixedPrecisionKVQuantizer(config, mask)
    k_hat = quantizer.dequantize(quantizer.quantize(k))

    logits_q = (q @ k_hat.T) * scale
    top1_q = torch.softmax(logits_q, dim=-1).argmax(dim=-1)
    recall_q = (top1_q == targets).float().mean().item() * 100

    drop = recall_fp - recall_q
    assert drop <= MAX_ALLOWED_RECALL_DROP[bits], (
        f"{bits}-bit: recall dropped {drop:.1f}pt vs full precision "
        f"(allowed {MAX_ALLOWED_RECALL_DROP[bits]}pt)"
    )
