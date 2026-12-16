"""
Regenerates the PNG charts in assets/ from the Stage 1 numbers reported in
README.md (test_distortion_bounds.py and test_kv_mixed_precision.py).

Not wired to re-run pytest itself — if the numbers in README.md change,
update NUMBERS below to match, then re-run this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

# Palette (light mode) — see dataviz skill reference/palette.md.
BLUE = "#257de0"      # categorical slot 1 — "measured" (ours)
ORANGE = "#f47230"     # categorical slot 2 — "paper's asymptotic value"
INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams.update({
    "font.family": "Malgun Gothic",  # Windows Korean-capable sans; DejaVu Sans has no Hangul glyphs
    "axes.unicode_minus": False,     # Malgun Gothic's minus glyph renders oddly otherwise
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECONDARY_INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(left=False)
    ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)


def chart_distortion_bounds():
    """Theorem 1: measured D_mse vs. the paper's own asymptotic bound, d=128."""
    bits = [1, 2, 3, 4]
    measured = [0.362, 0.117, 0.035, 0.010]
    paper_bound = [0.360, 0.117, 0.030, 0.009]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    x = range(len(bits))
    w = 0.34

    bars_m = ax.bar([i - w / 2 for i in x], measured, width=w, color=BLUE,
                     label="측정값", zorder=3)
    bars_p = ax.bar([i + w / 2 for i in x], paper_bound, width=w, color=ORANGE,
                     label="논문값", zorder=3)

    ax.set_yscale("log")
    # Plain decimal tick labels — the default log-scale scientific formatter
    # renders its exponent via mathtext, which doesn't pick up a CJK font
    # and corrupts the minus sign.
    yticks = [0.01, 0.03, 0.1, 0.3, 1]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:g}" for t in yticks])
    ax.set_ylim(0.006, 0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{b}-bit" for b in bits])
    ax.set_ylabel("D_mse (로그 스케일)")
    ax.set_title("MSE 왜곡률: 측정값 vs 논문 점근값 (d=128)", fontsize=12, pad=14, loc="left")

    for bars in (bars_m, bars_p):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", (rect.get_x() + rect.get_width() / 2, h),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=9, color=SECONDARY_INK)

    _clean_axes(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "distortion_bounds.png")
    plt.close(fig)


def chart_kv_mixed_precision():
    """Outlier-aware mixed precision vs. flat schemes (head_dim=128)."""
    labels = ["flat 2-bit", "flat 3-bit", "mixed 2.5-bit"]
    mse = [381.3, 111.6, 39.7]

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    x = range(len(labels))
    bars = ax.bar(x, mse, width=0.5, color=BLUE, zorder=3)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("평균제곱오차 (MSE)")
    ax.set_title("아웃라이어 채널 분리 효과 (head_dim=128, 아웃라이어 32채널)",
                  fontsize=12, pad=14, loc="left")

    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=9, color=SECONDARY_INK)

    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "kv_mixed_precision.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_distortion_bounds()
    chart_kv_mixed_precision()
    print(f"Charts written to {ASSETS_DIR}")
