"""Download and load the Planck 2018 (PR3) TT power spectra."""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams"
BINNED = "COM_PowerSpect_CMB-TT-binned_R3.01.txt"
FULL = "COM_PowerSpect_CMB-TT-full_R3.01.txt"

DEFAULT_DIR = Path("data/raw")


@dataclass
class Spectrum:
    """D_l = l(l+1) C_l / 2pi in uK^2, with asymmetric 1-sigma errors."""

    ell: np.ndarray
    dl: np.ndarray
    err_lo: np.ndarray
    err_hi: np.ndarray
    bestfit: np.ndarray | None = None  # Planck's own best-fit LCDM (binned file only)

    @property
    def sigma(self) -> np.ndarray:
        return 0.5 * (self.err_lo + self.err_hi)


def download(name: str, dest: Path = DEFAULT_DIR, force: bool = False) -> Path:
    """Fetch one file from the Planck archive (idempotent). Returns local path."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    if path.exists() and not force:
        return path
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(path)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Spectrum:
    arr = np.loadtxt(path, comments="#", ndmin=2)
    if arr.shape[1] < 4:
        raise ValueError(f"{path}: expected >=4 columns, got {arr.shape[1]}")
    best = arr[:, 4] if arr.shape[1] > 4 else None
    return Spectrum(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], best)


def load_binned(dest: Path = DEFAULT_DIR) -> Spectrum:
    return load(download(BINNED, dest))


def load_full(dest: Path = DEFAULT_DIR) -> Spectrum:
    return load(download(FULL, dest))
