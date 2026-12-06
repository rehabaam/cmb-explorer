"""Command line pipeline: download -> fit -> figures + results."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import data, fit as fitmod, plots
from .model import Cosmology, dl_tt


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cmbexplorer", description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=data.DEFAULT_DIR)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--lmin", type=float, default=30.0, help="lowest multipole included in the fit")
    ap.add_argument("--no-fit", action="store_true", help="skip the fit, use Planck 2018 parameters")
    a = ap.parse_args(argv)

    figs, res = a.out / "figures", a.out / "results"
    figs.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)

    print("[1/4] data")
    spec, full = data.load_binned(a.data_dir), data.load_full(a.data_dir)
    for n in (data.BINNED, data.FULL):
        print(f"      {n}  sha256={data.sha256(a.data_dir / n)[:12]}")
    plots.plt  # noqa: B018  (import side effect: Agg backend)

    print("[2/4] fit")
    if a.no_fit:
        best, summary = Cosmology(), {"fit": "skipped"}
    else:
        r = fitmod.fit(spec, lmin=a.lmin)
        best = r.best
        summary = {"fit": {"lmin": r.lmin, "chi2": r.chi2, "dof": r.dof, "chi2_red": r.chi2_red,
                           "camb_evals": r.n_eval},
                   "best": {**asdict(best), "ombh2": best.ombh2, "omch2": best.omch2},
                   "errors": r.errors}
        print(f"      chi2/dof = {r.chi2:.1f}/{r.dof} = {r.chi2_red:.2f}")
        for p in fitmod.PARAMS:
            print(f"      {p:8s} = {getattr(best, p):.4f} +/- {r.errors[p]:.4f}")
    # Planck's own best-fit curve as an independent reference
    m = spec.ell >= a.lmin
    ref = float((((spec.bestfit - spec.dl) / spec.sigma)[m] ** 2).sum())
    summary["planck_bestfit_chi2_same_bins"] = ref
    print(f"      (Planck's published best fit on the same bins: chi2 = {ref:.1f})")
    (res / "fit.json").write_text(json.dumps(summary, indent=2))

    print("[3/4] spectrum figure")
    txt = ""
    if not a.no_fit:
        txt = (f"fit $\\ell\\geq${a.lmin:.0f}:  $\\chi^2$/dof = {r.chi2:.0f}/{r.dof}\n"
               f"$H_0$={best.H0:.1f}  $\\Omega_b$={best.Omega_b:.4f}  $\\Omega_m$={best.Omega_m:.3f}\n"
               f"$n_s$={best.ns:.3f}  $\\ln10^{{10}}A_s$={best.ln10As:.3f}")
    plots.spectrum_with_fit(spec, full, best, figs / "tt_spectrum_fit.png", txt)

    print("[4/4] parameter variations")
    rows = []
    rows += plots.variation(spec, best, "Omega_b",
                            [round(best.Omega_b * f, 4) for f in (0.7, 0.85, 1.0, 1.15, 1.3)],
                            figs / "vary_omega_b.png", r"$\Omega_b$")
    rows += plots.variation(spec, best, "Omega_m",
                            [round(best.Omega_m * f, 4) for f in (0.7, 0.85, 1.0, 1.15, 1.3)],
                            figs / "vary_omega_m.png", r"$\Omega_m$")
    with open(res / "peak_variation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"done -> {figs}, {res}")


if __name__ == "__main__":
    main()
