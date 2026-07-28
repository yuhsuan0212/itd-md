"""Shared numerics for the commit-ledger analyses.

Global rules (apply everywhere):
- TIE_EPS = 0.044 is the measured bf16 frozen-risk fp noise floor (H200,
  2026-07: ~94% of duplicate evaluations bit-exact, rest <= 0.044): every ΔR
  comparison treats differences within TIE_EPS as numerical ties (AMBIGUOUS),
  never as decisions.
- Every reported statistic carries n and a bootstrap CI (resampled over
  prompts unless stated otherwise).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

# AAAI PDF requirements: no Type 3 fonts anywhere, including figures.
# Matplotlib's default pdf.fonttype=3 violates this; 42 embeds TrueType.
matplotlib.rcParams["pdf.fonttype"] = 42
import pandas as pd

TIE_EPS = 0.044
N_BOOT = 1000
BOOT_SEED = 0


def bootstrap_ci(
    values,
    stat=np.mean,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(point, lo, hi) percentile bootstrap over the first axis of ``values``.

    ``values`` is 1-D (one row per resampling unit — typically per prompt).
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = np.array([float(stat(arr[i])) for i in idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def stat_row(name: str, values, unit: str = "", stat=np.mean) -> dict:
    """One summary-table row: point estimate + bootstrap CI + n."""
    point, lo, hi = bootstrap_ci(values, stat=stat)
    arr = np.asarray(values, dtype=float)
    return {
        "stat": name,
        "value": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "n": int(np.sum(~np.isnan(arr))),
        "unit": unit,
    }


def per_prompt_then_ci(frame: pd.DataFrame, value_col: str, stat=np.mean) -> tuple:
    """Aggregate value_col per prompt (mean), then bootstrap over prompts."""
    per_prompt = frame.groupby("prompt_id")[value_col].mean().to_numpy()
    return bootstrap_ci(per_prompt, stat=stat)


def write_csv(df: pd.DataFrame, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def fig_to_outlined_pdf(fig) -> bytes:
    """Render a figure with ALL text converted to vector paths.

    AAAI forbids Type 3 fonts and CID/Identity-H encodings even inside
    figures; matplotlib's pdf backend emits one or the other (fonttype 3 or
    42). Routing through SVG with svg.fonttype='path' (matplotlib outlines
    the glyphs itself) and converting via cairosvg yields a PDF 1.5 with no
    font objects at all — outlines are explicitly sanctioned.
    """
    import io

    import cairosvg

    def render(dpi=None):
        with matplotlib.rc_context({"svg.fonttype": "path"}):
            buf = io.BytesIO()
            fig.savefig(buf, format="svg", dpi=dpi)
        return cairosvg.svg2pdf(bytestring=buf.getvalue())

    try:
        return render()
    except ValueError:
        # cairosvg caps <use> references at 100k; dense marker clouds (e.g.
        # the 2.2M-point b3 scatters) blow past it. Rasterize the heavy
        # artists (embedded PNG — allowed) and keep text/axes as paths.
        for ax in fig.get_axes():
            for coll in ax.collections:
                coll.set_rasterized(True)
            for ln in ax.get_lines():
                if len(ln.get_xdata()) > 5000:
                    ln.set_rasterized(True)
        return render(dpi=200)


def savefig(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.pdf"
    fig.tight_layout()
    path.write_bytes(fig_to_outlined_pdf(fig))
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def isotonic_fit(x, y):
    """Weighted PAVA isotonic regression of y on x (increasing).

    Returns (x_sorted, y_fitted) — a step function usable for plotting or
    interpolation. No sklearn dependency.
    """
    order = np.argsort(np.asarray(x, dtype=float), kind="stable")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    # pool adjacent violators
    level_y = list(ys)
    level_w = [1.0] * len(ys)
    level_n = [1] * len(ys)
    i = 0
    while i < len(level_y) - 1:
        if level_y[i] > level_y[i + 1] + 1e-15:
            w = level_w[i] + level_w[i + 1]
            y_new = (level_y[i] * level_w[i] + level_y[i + 1] * level_w[i + 1]) / w
            level_y[i : i + 2] = [y_new]
            level_w[i : i + 2] = [w]
            level_n[i : i + 2] = [level_n[i] + level_n[i + 1]]
            i = max(i - 1, 0)
        else:
            i += 1
    fitted = np.repeat(level_y, level_n)
    return xs, fitted


def quantile_normalize(values, n_q: int = 99):
    """Return the (1..n_q)/(n_q+1) quantiles — a scale-free shape summary for
    cross-backbone comparison (compare shapes, never transfer raw values)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    qs = np.linspace(0, 1, n_q + 2)[1:-1]
    return qs, np.quantile(arr, qs)
