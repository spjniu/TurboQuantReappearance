"""
KV-cache-style application of TurboQuant (paper Sec. 4.2-4.3, applied here
to arbitrary, non-unit-norm vectors such as attention key/value rows).

TurboQuant's quantizer (quantizer.py) assumes unit-norm input. Real KV
vectors aren't unit-norm, so we decompose x = norm * direction, quantize
only the direction, and store norm as a separate float32 scalar per vector
(the paper does this too, but doesn't count the norm's bits against its
reported compression ratio — we count it explicitly in
effective_bits_per_value() below, since an honest effective-rate number is
the point of this reimplementation).

Outlier-channel handling (Sec 4.3): the paper splits head_dim channels into
an "outlier" set (quantized at higher bit-width) and a "regular" set
(quantized at lower bit-width), but never states how outlier channels are
selected. We use the same RMS-magnitude top-k heuristic as other public
TurboQuant implementations we cross-checked against — this is OUR choice,
not a result from the paper, and is called out here and in the README.

NOTE on the paper's own worked example: Sec 4.3 says "32 outlier channels
at 3 bits, 96 regular channels at 2 bits" gives an effective 2.5 bits/value
on head_dim=128. That arithmetic is wrong: (32*3 + 96*2)/128 = 2.25, not
2.5. We use a corrected example instead — see tests/test_kv_mixed_precision.py.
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

    Heuristic choice (paper does not specify) — see module docstring.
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

    def effective_bits_per_value(self, count_norm_overhead: bool = True, num_norm_scalars: int = 2) -> float:
        regular = self.head_dim - self.num_outlier_channels
        bits = (self.num_outlier_channels * self.outlier_bits + regular * self.regular_bits) / self.head_dim
        if count_norm_overhead:
            # One fp32 norm PER channel group (outlier + regular are each
            # renormalized to their own unit sphere before quantizing —
            # see MixedPrecisionKVQuantizer — so there are 2, not 1).
            bits += (32.0 * num_norm_scalars) / self.head_dim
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
        """
        x: (..., head_dim), arbitrary norm.

        IMPORTANT: each channel group is renormalized to ITS OWN unit norm
        before quantizing, not the full vector's norm. TurboQuantMSE's
        codebook is calibrated for the sphere-coordinate density at the
        *subspace's* dimensionality (n_outlier or n_regular channels) — a
        raw slice of the full-vector unit direction generally has norm < 1
        in that subspace, which is off-distribution for that codebook and
        quantizes badly. Splitting into two independently-normalized groups
        is also what the KV-cache literature (e.g. the baseline we
        cross-check against) actually does.
        """
        out = {}
        if self.outlier_q is not None:
            x_out = x[..., self.outlier_mask]
            norm_out = x_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            out["outlier_norm"] = norm_out.squeeze(-1)
            out["outlier_idx"] = self.outlier_q.quantize(x_out / norm_out)
        if self.regular_q is not None:
            x_reg = x[..., self.regular_mask]
            norm_reg = x_reg.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            out["regular_norm"] = norm_reg.squeeze(-1)
            out["regular_idx"] = self.regular_q.quantize(x_reg / norm_reg)
        return out

    def dequantize(self, packed) -> torch.Tensor:
        shape = None
        parts = {}
        if self.outlier_q is not None:
            direction = self.outlier_q.dequantize(packed["outlier_idx"])
            parts["outlier"] = direction * packed["outlier_norm"].unsqueeze(-1)
            shape = direction.shape[:-1]
        if self.regular_q is not None:
            direction = self.regular_q.dequantize(packed["regular_idx"])
            parts["regular"] = direction * packed["regular_norm"].unsqueeze(-1)
            shape = direction.shape[:-1]

        x_hat = torch.zeros(*shape, self.config.head_dim, dtype=self.config.dtype, device=self.config.device)
        if "outlier" in parts:
            x_hat[..., self.outlier_mask] = parts["outlier"]
        if "regular" in parts:
            x_hat[..., self.regular_mask] = parts["regular"]
        return x_hat
