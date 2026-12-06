import numpy as np
import pytest

from cmbexplorer import data
from cmbexplorer.model import Cosmology, dl_tt, peaks

SAMPLE = """# l Dl -dDl +dDl BestFit
 5.0e+01 1.5e+03 5.0e+01 6.0e+01 1.4e+03
 8.0e+01 2.0e+03 5.0e+01 5.0e+01 2.1e+03
"""


def test_load_parses_columns(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text(SAMPLE)
    s = data.load(f)
    assert s.ell.tolist() == [50.0, 80.0]
    assert s.bestfit is not None
    assert s.sigma.tolist() == [55.0, 50.0]


def test_load_without_bestfit_column(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("# l Dl -d +d\n2 225 132 533\n")
    assert data.load(f).bestfit is None


def test_cosmology_densities():
    c = Cosmology(H0=70, Omega_b=0.05, Omega_m=0.3)
    assert c.ombh2 == pytest.approx(0.0245)
    assert c.omch2 == pytest.approx(0.1225)
    assert c.Omega_L == pytest.approx(0.7)


def test_unphysical_rejected():
    with pytest.raises(ValueError):
        dl_tt(Cosmology(Omega_b=0.4, Omega_m=0.3))


@pytest.fixture(scope="module")
def fiducial():
    return dl_tt(Cosmology(), lmax=1600)


def test_acoustic_peaks_in_known_place(fiducial):
    (l1, d1), (l2, d2), (l3, d3) = peaks(*fiducial)
    assert 215 < l1 < 225 and 530 < l2 < 545 and 805 < l3 < 820
    assert 5400 < d1 < 6000 and d1 > d2 and d1 > d3


def test_more_baryons_raises_first_peak_lowers_second():
    lo = peaks(*dl_tt(Cosmology(Omega_b=0.040), lmax=1600))
    hi = peaks(*dl_tt(Cosmology(Omega_b=0.060), lmax=1600))
    assert hi[0][1] > lo[0][1]  # baryon loading boosts odd peaks
    assert hi[1][1] < lo[1][1]  # and suppresses even ones


def test_more_matter_shifts_peaks_to_lower_ell():
    lo = peaks(*dl_tt(Cosmology(Omega_m=0.27), lmax=1600))
    hi = peaks(*dl_tt(Cosmology(Omega_m=0.40), lmax=1600))
    assert all(h[0] < l[0] for h, l in zip(hi, lo))


@pytest.mark.skipif(not (data.DEFAULT_DIR / data.BINNED).exists(), reason="data not downloaded")
def test_fiducial_model_close_to_planck_bestfit_column():
    s = data.load_binned()
    l, d = dl_tt(Cosmology())
    m = s.ell >= 30
    chi2 = (((np.interp(s.ell, l, d) - s.bestfit) / s.sigma)[m] ** 2).sum()
    assert chi2 < 0.5 * m.sum()  # our CAMB setup reproduces Planck's curve to well under 1 sigma/bin
