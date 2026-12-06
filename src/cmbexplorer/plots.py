"""Figures: the spectrum with the fit, and parameter-variation panels."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Spectrum
from .model import Cosmology, dl_tt, peaks

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def _data(ax, spec: Spectrum, full: Spectrum | None = None):
    if full is not None:
        m = full.ell < 30
        ax.errorbar(full.ell[m], full.dl[m], [full.err_lo[m], full.err_hi[m]], fmt=".", ms=3,
                    color="0.55", lw=0.8, label="Planck 2018 (low-$\\ell$, unbinned)")
    ax.errorbar(spec.ell, spec.dl, [spec.err_lo, spec.err_hi], fmt="o", ms=3, color="k",
                lw=0.8, label="Planck 2018 (binned)")


def spectrum_with_fit(spec, full, best: Cosmology, out: Path, chi2_txt: str = ""):
    l, d = dl_tt(best)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    _data(a, spec, full)
    a.plot(l[2:], d[2:], color="C3", lw=1.5, label="best-fit $\\Lambda$CDM (CAMB)")
    for i, (lp, dp) in enumerate(peaks(l, d, 3), 1):
        dx = {1: 0, 2: -4, 3: 4}[i]
        a.annotate(f"{i}: $\\ell\\approx${lp:.0f}", (lp, dp), xytext=(dx, 12),
                   textcoords="offset points", ha="center", fontsize=8)
    a.set_ylabel("$D_\\ell^{TT}=\\ell(\\ell+1)C_\\ell/2\\pi\\;[\\mu K^2]$")
    a.set_ylim(0, 7200)
    a.legend(frameon=False, loc="upper right", fontsize=8)
    if chi2_txt:
        a.text(0.5, 0.72, chi2_txt, transform=a.transAxes, va="top", fontsize=8)
    m = spec.ell >= 30
    mod = np.interp(spec.ell, l, d)
    b.axhline(0, color="C3", lw=1)
    b.errorbar(spec.ell[m], ((spec.dl - mod) / spec.sigma)[m], 1, fmt="o", ms=3, color="k", lw=0.8)
    b.set_ylabel("(data$-$model)/$\\sigma$")
    b.set_xlabel("multipole $\\ell$")
    b.set_xlim(0, 2550)
    fig.savefig(out)
    plt.close(fig)


def variation(spec: Spectrum, base: Cosmology, param: str, values: list[float], out: Path,
              label: str, lmax_plot: int = 2000) -> list[dict]:
    """Vary one density parameter (h, A_s, n_s fixed; flat), plot spectra, return peak table."""
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], hspace=0.12, wspace=0.28)
    a = fig.add_subplot(gs[:, 0])
    bl = fig.add_subplot(gs[0, 1])
    bh = fig.add_subplot(gs[1, 1], sharex=bl)
    _data(a, spec)
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(values)))
    rows = []
    for v, col in zip(values, cols):
        c = base.with_(**{param: v})
        l, d = dl_tt(c)
        pk = peaks(l, d, 3)
        rows.append({"param": param, "value": v, "ombh2": c.ombh2, "omch2": c.omch2,
                     **{f"l{i+1}": p[0] for i, p in enumerate(pk)},
                     **{f"D{i+1}": p[1] for i, p in enumerate(pk)}})
        tag = "  (best fit)" if np.isclose(v, getattr(base, param)) else ""
        a.plot(l[2:lmax_plot], d[2:lmax_plot], color=col, lw=1.4, label=f"{label}={v:.3f}{tag}")
    a.set_xlim(2, lmax_plot)
    a.set_ylim(0, 7200)
    a.set_xlabel("multipole $\\ell$")
    a.set_ylabel("$D_\\ell^{TT}\\;[\\mu K^2]$")
    a.legend(frameon=False, fontsize=8)
    x = [r["value"] for r in rows]
    for k, mk in zip((1, 2, 3), "os^"):
        bl.plot(x, [r[f"l{k}"] for r in rows], mk + "-", ms=4, label=f"peak {k}")
        bh.plot(x, [r[f"D{k}"] for r in rows], mk + "-", ms=4)
    bl.set_ylabel("peak position $\\ell$")
    bh.set_ylabel("peak height $[\\mu K^2]$")
    bh.set_xlabel(label)
    bl.tick_params(labelbottom=False)
    bl.legend(frameon=False, fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    return rows
