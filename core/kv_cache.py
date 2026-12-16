"""
KV-cache-style application of TurboQuant (paper Sec. 4.2-4.3, applied here
to arbitrary, non-unit-norm vectors such as attention key/value rows).

TurboQuant's quantizer (quantizer.py) assumes unit-norm input. Real KV
vectors aren't unit-norm, so we decompose x = norm * direction, quantize
only the direction, and store norm as a separate float32 scalar per vector.

Outlier-channel handling (Sec 4.3): the paper splits head_dim channels into
an "outlier" set (quantized at higher bit-width) and a "regular" set
(quantized at lower bit-width), but never states how outlier channels are
selected. We use an RMS-magnitude top-k heuristic — this is OUR choice,
not a result from the paper.

NOTE on the paper's own worked example: Sec 4.3 says "32 outlier channels
at 3 bits, 96 regular channels at 2 bits" gives an effective 2.5 bits/value
on head_dim=128. That arithmetic is wrong: (32*3 + 96*2)/128 = 2.25, not
2.5. We use a corrected example instead — see tests for KV mixed precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .quantizer import TurboQuantConfig, TurboQuantMSE


def select_outlier_channels(sample: torch.Tensor, num_outliers: int) -> torch.Tensor:
    """
    sample: (N, head_dim) representative vectors (e.g. a batch of K rows).
    Returns a bool mask of shape (head_dim,), True for the `num_outliers`
    channels with the largest RMS magnitude across the sample.
    """
    rms = sample.float().pow(2).mean(dim=0).sqrt()
    _, top_idx = rms.topk(min(num_outliers, rms.shape[0]))
    mask = torch.zeros(rms.shape[0], dtype=torch.bool, device=sample.device)
    mask[top_idx] = True
    return mask


@dataclass
class MixedPrecisionConfig:
    head_dim: int
    num_outlier_channels: int
    outlier_bits: int
    regular_bits: int
    device: torch.device | None = None
    dtype: torch.dtype = torch.float32

    def effective_bits_per_value(self, count_norm_overhead: bool = True) -> float:
        regular = self.head_dim - self.num_outlier_channels
        bits = (self.num_outlier_channels * self.outlier_bits + regular * self.regular_bits) / self.head_dim
        if count_norm_overhead:
            bits += 32.0 / self.head_dim
        return bits


class MixedPrecisionKVQuantizer:
    """
    Per-vector pipeline: norm/direction split -> outlier/regular channel
    split -> independent TurboQuantMSE quantizers for each channel group.
    """

    def __init__(self, config: MixedPrecisionConfig, outlier_mask: torch.Tensor):
        self.config = config
        self.outlier_mask = outlier_mask
        self.regular_mask = ~outlier_mask

        n_outlier = int(outlier_mask.sum().item())
        n_regular = config.head_dim - n_outlier

        self.outlier_q = TurboQuantMSE(TurboQuantConfig(
            head_dim=n_outlier, bit_width=config.outlier_bits,
            device=config.device, dtype=config.dtype, rotation_seed=1,
        )) if n_outlier > 0 else None

        self.regular_q = TurboQuantMSE(TurboQuantConfig(
            head_dim=n_regular, bit_width=config.regular_bits,
            device=config.device, dtype=config.dtype, rotation_seed=2,
        )) if n_regular > 0 else None

    def quantize(self, x: torch.Tensor):
        """x: (..., head_dim), arbitrary norm."""
        norm = x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        direction = x / norm

        out = {"norm": norm.squeeze(-1)}
        if self.outlier_q is not None:
            out["outlier_idx"] = self.outlier_q.quantize(direction[..., self.outlier_mask])
        if self.regular_q is not None:
            out["regular_idx"] = self.regular_q.quantize(direction[..., self.regular_mask])
        return out

    def dequantize(self, packed) -> torch.Tensor:
        norm = packed["norm"].unsqueeze(-1)
        shape = norm.shape[:-1]
        x_hat = torch.zeros(*shape, self.config.head_dim, dtype=self.config.dtype, device=self.config.device)
        if self.outlier_q is not None:
            x_hat[..., self.outlier_mask] = self.outlier_q.dequantize(packed["outlier_idx"])
        if self.regular_q is not None:
            x_hat[..., self.regular_mask] = self.regular_q.dequantize(packed["regular_idx"])
        return x_hat * norm
