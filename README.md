# CMB power spectrum explorer

A small, reproducible pipeline: download the Planck 2018 temperature power spectrum, plot the
acoustic peaks, fit a flat ΛCDM model with CAMB, and show how Ωb and Ωm move the peaks.

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/cmbexplorer          # download -> fit -> figures/ + results/  (~20 s)
.venv/bin/pytest               # 8 tests, ~3 s
```

## Pipeline

| stage | module | what it does |
|---|---|---|
| data | `data.py` | Fetches `COM_PowerSpect_CMB-TT-{binned,full}_R3.01.txt` from the Planck 2018 (PR3) archive at IRSA, idempotently, into `data/raw/` and prints SHA-256 prefixes. |
| model | `model.py` | `Cosmology(H0, Ωb, Ωm, ln10¹⁰As, ns)` → lensed D_ℓ^TT with CAMB (flat, Σmν = 0.06 eV, τ fixed at 0.054). Also a peak finder (parabolic refinement). |
| fit | `fit.py` | Levenberg–Marquardt χ² fit to the binned spectrum for ℓ ≥ 30; 1σ errors from the Jacobian. |
| plots | `plots.py` | Spectrum + residuals, and one-parameter variation panels. |

Outputs: `figures/tt_spectrum_fit.png`, `figures/vary_omega_b.png`, `figures/vary_omega_m.png`,
`results/fit.json`, `results/peak_variation.csv`.

## Results

![fit](figures/tt_spectrum_fit.png)

Fit to 83 − 5 = 78 degrees of freedom: **χ² = 72.2 (χ²/dof = 0.93)**.

| parameter | fit | Planck 2018 (TT,TE,EE+lowE+lensing) |
|---|---|---|
| H0 | 65.4 ± 0.7 | 67.4 ± 0.5 |
| Ωb | 0.0516 ± 0.0009 | 0.0493 |
| Ωm | 0.342 ± 0.011 | 0.315 ± 0.007 |
| ln10¹⁰As | 3.056 ± 0.005 | 3.044 ± 0.014 |
| ns | 0.954 ± 0.004 | 0.965 ± 0.004 |

The recovered values are in the right place but a few σ from Planck's published ones (ns most
clearly). That is expected from this simplified setup, see Limitations. For reference, Planck's own
best-fit curve gives χ² = 65 on the same bins.

### How Ωb and Ωm move the peaks

Each panel varies one parameter by ±30 % around the best fit with **h, As, ns held fixed** and the
universe kept flat (ΩΛ = 1 − Ωm). Varying Ωb holds Ωm fixed; varying Ωm holds Ωb fixed.

![Ωb](figures/vary_omega_b.png)
![Ωm](figures/vary_omega_m.png)

| | Ωb 0.036 → 0.067 | Ωm 0.239 → 0.444 |
|---|---|---|
| peak 1 position | ℓ 216.8 → 225.0 | ℓ 229.6 → 214.8 |
| peak 3 position | ℓ 792 → 835 | ℓ 865 → 781 |
| peak 1 height | 5040 → 6500 µK² | 7110 → 4880 µK² |
| peak 2 height | 2770 → 2430 µK² | 3150 → 2240 µK² |

* **Ωb: mostly heights.** More baryons load the acoustic oscillator: odd (compression) peaks grow,
  even (rarefaction) peaks shrink, so the peak-1/peak-2 ratio is a clean baryon probe. Positions move
  only a few percent (peak 1: +4 %, peak 3: +5 %). Ωm is held fixed here, so more baryons means
  less cold dark matter (ωc falls as ωb rises).
* **Ωm: positions and heights.** At fixed h, raising Ωm raises ωc = (Ωm−Ωb)h², which changes the
  matter-radiation ratio at decoupling (less driving, lower peaks) and also changes the angular-diameter
  distance to last scattering (peaks move to lower ℓ).

Caveat on interpretation: these are *partial* derivatives. The data constrain combinations
(e.g. the acoustic angular scale θ*), so a real fit trades parameters against each other, which is why
the best-fit H0 and Ωm sit off the Planck values together (geometric degeneracy).

## Limitations

* Diagonal errors only (symmetrised ±σ); the binned file carries no covariance matrix.
* The model is evaluated at bin centres, ignoring bin-window functions.
* TT only, ℓ ≥ 30. τ fixed, so As is really constraining As·e^(−2τ). No TE/EE, no lensing reconstruction.
* The binned spectrum is already foreground-subtracted, so no nuisance parameters are fit; the
  official Planck likelihood (plik) is the right tool for publication-grade parameters.
* CAMB runs at `lens_potential_accuracy=1`; adequate for this purpose, not for precision work.

## Data

Planck Collaboration, *Planck 2018 results. I & V*, A&A 641 (2020). Files from the Planck Legacy
Archive mirror at IRSA: `irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/`.

## License

MIT, see [LICENSE](LICENSE).
