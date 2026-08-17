"""Figures for a permeation run.

Three plots, each answering a different question:

    permeation_curves   did anything cross, and how much?
    fit_diagnostic      was the fitted window the right one?
    flux_comparison     which ions crossed, relative to each other?

The fit diagnostic is the important one. A flux is only as trustworthy as
the window it was fitted over, and reading R-squared off a table is a much
worse way to check that than looking at the line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from compute import PermeationResult

matplotlib.use("Agg")  # no display needed; write files

# Colourblind-safe, ordered so the first series is the most distinct.
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.frameon": False,
})


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _significant(result: PermeationResult, threshold: float = 0.01) -> List[str]:
    """Elements with a flux worth plotting on their own axis."""
    return [e for e, f in result.fits.items() if abs(f.slope) >= threshold]


def permeation_curves(result: PermeationResult, path: Optional[Path] = None,
                      separate_axes: bool = True):
    """Accumulated permeation against time.

    Minor elements are split onto a second panel by default. Sharing one
    axis when Na is 6 umol/cm2/h and K is 0.001 flattens everything into a
    line along the bottom, which hides real structure in the minor species.
    """
    major = _significant(result)
    minor = [e for e in result.n_umol_cm2.columns if e not in major]

    if separate_axes and major and minor:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        axes, major, minor = [ax], list(result.n_umol_cm2.columns), []

    def draw(ax, elements, title):
        for i, element in enumerate(elements):
            fit = result.fits[element]
            ax.plot(result.times_h, result.n_umol_cm2[element],
                    marker=MARKERS[i % len(MARKERS)], color=PALETTE[i % len(PALETTE)],
                    linestyle=LINESTYLES[i % len(LINESTYLES)], linewidth=1.6,
                    markersize=5, label=f"{element}  ({fit.slope:.3g})")
        _style(ax)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel(r"Accumulated permeation ($\mu$mol cm$^{-2}$)")
        ax.set_title(title)
        ax.legend(title=r"J ($\mu$mol cm$^{-2}$ h$^{-1}$)", loc="upper left")

    if len(axes) == 2:
        draw(axes[0], major, "Permeating species")
        draw(axes[1], minor, "Below detection")
    else:
        draw(axes[0], major, "Cation permeation")

    fig.suptitle(result.config.experiment_id, fontsize=11, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def fit_diagnostic(result: PermeationResult, elements: Optional[List[str]] = None,
                   path: Optional[Path] = None):
    """Show which points the flux was fitted over, and which were excluded.

    Excluded points are drawn hollow. If the auto-window dropped an
    induction period, you see it here rather than inferring it from a lag
    time in a table.
    """
    elements = elements or _significant(result) or list(result.n_umol_cm2.columns)[:1]
    n = len(elements)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)

    for i, element in enumerate(elements):
        ax = _style(axes[0][i])
        fit = result.fits[element]
        y = result.n_umol_cm2[element].to_numpy()
        used = np.zeros(len(y), dtype=bool)
        used[fit.indices] = True

        # Shade the fitted region.
        t_used = result.times_h[used]
        ax.axvspan(t_used.min(), t_used.max(), color=PALETTE[0], alpha=0.07, zorder=0)

        line_t = np.linspace(result.times_h.min(), result.times_h.max(), 100)
        ax.plot(line_t, fit.slope * line_t + fit.intercept,
                color=PALETTE[3], linewidth=1.4, zorder=1,
                label=f"J = {fit.slope:.4g}\n$R^2$ = {fit.r_squared:.4f}")

        ax.plot(result.times_h[used], y[used], "o", color=PALETTE[0],
                markersize=7, zorder=3, label=f"fitted (n={used.sum()})")
        if (~used).any():
            ax.plot(result.times_h[~used], y[~used], "o", markerfacecolor="white",
                    markeredgecolor=PALETTE[0], markersize=7, zorder=3,
                    label="excluded")

        if 0 < fit.lag_time_h < result.times_h.max():
            ax.axvline(fit.lag_time_h, color="grey", linestyle=":", linewidth=1.2,
                       zorder=2)
            ax.annotate(f"$t_{{lag}}$ = {fit.lag_time_h:.2f} h",
                        xy=(fit.lag_time_h, ax.get_ylim()[1] * 0.05),
                        xytext=(4, 0), textcoords="offset points",
                        fontsize=9, color="grey")

        ax.axhline(0, color="black", linewidth=0.6, alpha=0.4)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel(r"Accumulated permeation ($\mu$mol cm$^{-2}$)")
        ax.set_title(f"{element}: steady-state fit")
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(result.config.experiment_id, fontsize=11, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def flux_comparison(result: PermeationResult, path: Optional[Path] = None,
                    log_scale: bool = True):
    """Flux per element, ranked. This is the selectivity picture."""
    fluxes = {e: f.slope for e, f in result.fits.items()}
    order = sorted(fluxes, key=lambda e: fluxes[e])
    values = [max(fluxes[e], 0.0) for e in order]

    fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(order) + 2.2))
    floor = 1e-4
    plotted = [max(v, floor) for v in values] if log_scale else values
    colours = [PALETTE[0] if v >= 0.01 else "#BBBBBB" for v in values]

    bars = ax.barh(order, plotted, color=colours, height=0.6)
    if log_scale:
        ax.set_xscale("log")
        ax.set_xlim(floor, max(plotted) * 3)

    for bar, value in zip(bars, values):
        label = f"{value:.3g}" if value >= 0.01 else "< LOD"
        ax.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9)

    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Flux ($\mu$mol cm$^{-2}$ h$^{-1}$)"
                  + (", log scale" if log_scale else ""))
    ax.set_title(f"{result.config.experiment_id}: cation flux")
    fig.tight_layout()
    return _save(fig, path)


def _save(fig, path: Optional[Path]):
    if path is None:
        return fig
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def render_all(result: PermeationResult, outdir: str | Path) -> Dict[str, Path]:
    """Write every figure for a run. Returns {name: path}."""
    outdir = Path(outdir)
    return {
        "permeation_curves": permeation_curves(result, outdir / "permeation_curves.png"),
        "fit_diagnostic": fit_diagnostic(result, path=outdir / "fit_diagnostic.png"),
        "flux_comparison": flux_comparison(result, path=outdir / "flux_comparison.png"),
    }


if __name__ == "__main__":
    import sys
    from compute import compute
    from config import load_config
    from parse import load

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "runs/example.yaml")
    run = load(cfg.raw_file)
    result = compute(run.concentrations, cfg, loq=run.loq)

    written = render_all(result, Path("outputs") / cfg.experiment_id)
    for name, path in written.items():
        print(f"{name:20s} {path}")