"""Flat LCDM theory spectrum via CAMB, parametrised the way people think about it.

Free parameters are (H0, Omega_b, Omega_m, ln10^10 A_s, n_s); tau is held fixed
because the l>=30 temperature spectrum only constrains A_s*exp(-2 tau).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import camb
import numpy as np
from scipy.signal import find_peaks

LMAX = 2600
TAU = 0.054  # Planck 2018 reionisation optical depth, held fixed


@dataclass(frozen=True)
class Cosmology:
    H0: float = 67.4
    Omega_b: float = 0.0493
    Omega_m: float = 0.315
    ln10As: float = 3.044
    ns: float = 0.965

    @property
    def h(self) -> float:
        return self.H0 / 100.0

    @property
    def ombh2(self) -> float:
        return self.Omega_b * self.h**2

    @property
    def omch2(self) -> float:
        return (self.Omega_m - self.Omega_b) * self.h**2

    @property
    def Omega_L(self) -> float:
        return 1.0 - self.Omega_m

    def with_(self, **kw) -> "Cosmology":
        return replace(self, **kw)


def dl_tt(c: Cosmology, lmax: int = LMAX) -> tuple[np.ndarray, np.ndarray]:
    """Lensed D_l^TT in uK^2 for l = 0..lmax."""
    if not 0 < c.Omega_b < c.Omega_m < 1:
        raise ValueError(f"unphysical densities: Omega_b={c.Omega_b}, Omega_m={c.Omega_m}")
    p = camb.set_params(
        H0=c.H0, ombh2=c.ombh2, omch2=c.omch2, mnu=0.06, omk=0, tau=TAU,
        As=np.exp(c.ln10As) * 1e-10, ns=c.ns, lmax=lmax,
        lens_potential_accuracy=1,
    )
    res = camb.get_results(p)
    cl = res.get_cmb_power_spectra(p, CMB_unit="muK", raw_cl=False)["total"][:, 0]
    return np.arange(cl.size), cl


def peaks(ell: np.ndarray, dl: np.ndarray, n: int = 3, lmin: int = 100, lmax: int = 1500):
    """First n acoustic peaks (l, D_l), refined by a parabola through the top 3 points."""
    m = (ell >= lmin) & (ell <= lmax)
    l, d = ell[m], dl[m]
    idx, _ = find_peaks(d, prominence=0.02 * d.max())
    out = []
    for i in idx[:n]:
        a, b, c = d[i - 1], d[i], d[i + 1]
        off = 0.5 * (a - c) / (a - 2 * b + c)
        out.append((l[i] + off, b - 0.25 * (a - c) * off))
    return out
