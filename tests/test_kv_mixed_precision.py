"""
KV-cache outlier-aware mixed-precision test (paper Sec. 4.3).

The paper's own worked example for a 2.5-bit effective config is
arithmetically wrong: "32 outlier channels at 3 bits, 96 regular channels
at 2 bits" on head_dim=128 gives (32*3 + 96*2)/128 = 2.25, not 2.5.

We use a corrected config that actually equals 2.5 bits/value while keeping
the paper's qualitative shape (outlier channels get strictly more bits than
regular ones): 32 outlier channels @ 4 bits + 96 regular channels @ 2 bits
=> (32*4 + 96*2)/128 = 320/128 = 2.5 exactly.
"""

import pytest
import torch

from turboquant.kv_cache import MixedPrecisionConfig, MixedPrecisionKVQuantizer, select_outlier_channels
from turboquant.quantizer import TurboQuantConfig, TurboQuantMSE

HEAD_DIM = 128
N_OUTLIER = 32
N_VECTORS = 4000
SEED = 0


def make_outlier_vectors(n: int, d: int, n_outlier: int, outlier_scale: float, seed: int):
    """Vectors where `n_outlier` fixed channels have much larger magnitude
    than the rest — the regime outlier-aware quantization targets."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    x[:, :n_outlier] *= outlier_scale
    return x


def test_papers_worked_example_does_not_add_up():
    paper_claimed = 2.5
    paper_actual = (N_OUTLIER * 3 + (HEAD_DIM - N_OUTLIER) * 2) / HEAD_DIM
    assert abs(paper_actual - paper_claimed) > 0.1, "expected the paper's own example to be wrong"


def test_corrected_config_hits_exactly_2_5_bits():
    config = MixedPrecisionConfig(head_dim=HEAD_DIM, num_outlier_channels=N_OUTLIER,
                                   outlier_bits=4, regular_bits=2)
    assert config.effective_bits_per_value(count_norm_overhead=False) == pytest.approx(2.5)


def test_outlier_channels_are_detected_correctly():
    x = make_outlier_vectors(N_VECTORS, HEAD_DIM, N_OUTLIER, outlier_scale=10.0, seed=SEED)
    mask = select_outlier_channels(x, N_OUTLIER)
    detected = mask.nonzero(as_tuple=True)[0]
    assert (detected < N_OUTLIER).all(), "the synthetically-injected outlier channels (0..N_OUTLIER) should all be detected"


def test_mixed_precision_beats_flat_schemes():
    x = make_outlier_vectors(N_VECTORS, HEAD_DIM, N_OUTLIER, outlier_scale=10.0, seed=SEED)
    direction = x / x.norm(dim=-1, keepdim=True)
    mask = select_outlier_channels(x, N_OUTLIER)

    def flat_mse(bit_width):
        q = TurboQuantMSE(TurboQuantConfig(head_dim=HEAD_DIM, bit_width=bit_width, rotation_seed=SEED))
        x_hat = q.unrotate(q.codebook[q.quantize(direction)]) * x.norm(dim=-1, keepdim=True)
        return (x - x_hat).pow(2).sum(dim=-1).mean().item()

    mse_flat2 = flat_mse(2)
    mse_flat3 = flat_mse(3)

    config = MixedPrecisionConfig(head_dim=HEAD_DIM, num_outlier_channels=N_OUTLIER,
                                   outlier_bits=4, regular_bits=2)
    mixer = MixedPrecisionKVQuantizer(config, mask)
    x_hat = mixer.dequantize(mixer.quantize(x))
    mse_mixed = (x - x_hat).pow(2).sum(dim=-1).mean().item()

    # The whole point of outlier-aware quantization: at a LOWER average
    # bit-width (2.5 vs 3.0), it should still beat flat 2-bit badly, and in
    # this outlier-heavy synthetic regime it can even beat flat 3-bit,
    # because the few channels that actually carry large magnitude get
    # more bits than a flat scheme can afford to give everyone.
    assert mse_mixed < mse_flat2 * 0.5, f"mixed ({mse_mixed:.2f}) should clearly beat flat 2-bit ({mse_flat2:.2f})"
    assert mse_mixed < mse_flat3, f"mixed ({mse_mixed:.2f}) should beat flat 3-bit ({mse_flat3:.2f}) in this outlier-heavy regime"
