"""Least-squares LCDM fit of the binned Planck TT spectrum."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .data import Spectrum
from .model import Cosmology, dl_tt

PARAMS = ("H0", "Omega_b", "Omega_m", "ln10As", "ns")
# Rough 1-sigma scales so the optimiser sees well-conditioned steps.
SCALES = np.array([1.0, 0.002, 0.01, 0.02, 0.005])


def model_at(c: Cosmology, ell: np.ndarray) -> np.ndarray:
    """Model D_l at (non-integer) bin centres. Bin-window effects are ignored."""
    l, d = dl_tt(c)
    return np.interp(ell, l, d)


@dataclass
class FitResult:
    best: Cosmology
    errors: dict[str, float]
    chi2: float
    dof: int
    lmin: float
    n_eval: int

    @property
    def chi2_red(self) -> float:
        return self.chi2 / self.dof


def fit(spec: Spectrum, start: Cosmology = Cosmology(), lmin: float = 30.0,
        free: tuple[str, ...] = PARAMS) -> FitResult:
    m = spec.ell >= lmin
    ell, y, sig = spec.ell[m], spec.dl[m], spec.sigma[m]
    idx = [PARAMS.index(p) for p in free]
    x0 = np.array([getattr(start, p) for p in PARAMS])
    n_eval = 0

    def cosmo(x_free):
        x = x0.copy()
        x[idx] = x_free
        return Cosmology(**dict(zip(PARAMS, x)))

    def resid(x_free):
        nonlocal n_eval
        n_eval += 1
        return (model_at(cosmo(x_free), ell) - y) / sig

    sol = least_squares(resid, x0[idx], x_scale=SCALES[idx], diff_step=1e-3, method="lm"
                        if len(idx) <= len(y) else "trf")
    J = sol.jac
    cov = np.linalg.inv(J.T @ J)
    errs = {p: float(np.sqrt(cov[i, i])) for i, p in enumerate(free)}
    chi2 = float(2 * sol.cost)
    return FitResult(cosmo(sol.x), errs, chi2, len(y) - len(idx), lmin, n_eval)
