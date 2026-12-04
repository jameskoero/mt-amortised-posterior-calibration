# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Minimal EDI (SEG) reader for impedance tensors; returns freq, Z (F,2,2) complex, Zvar (F,2,2)."""
import re, numpy as np

def _block(txt, key):
    m = re.search(r">%s[^\n]*\n(.*?)(?=\n>|\Z)" % re.escape(key), txt, re.S)
    if not m: return None
    return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))])

def read_edi(path):
    txt = open(path, errors="ignore").read()
    f = _block(txt, "FREQ")
    if f is None: return None
    n = len(f); Z = np.zeros((n, 2, 2), complex); V = np.full((n, 2, 2), np.nan)
    for (i, j, nm) in [(0, 0, "ZXX"), (0, 1, "ZXY"), (1, 0, "ZYX"), (1, 1, "ZYY")]:
        r, im, v = _block(txt, nm + "R"), _block(txt, nm + "I"), _block(txt, nm + ".VAR")
        if r is None or im is None or len(r) != n: return None
        Z[:, i, j] = r + 1j * im
        if v is not None and len(v) == n: V[:, i, j] = v
    ok = np.abs(Z).max((1, 2)) < 1e30
    return f[ok], Z[ok], V[ok]

def det_invariant(f, Z):
    zd = np.sqrt(Z[:, 0, 0] * Z[:, 1, 1] - Z[:, 0, 1] * Z[:, 1, 0] + 0j)
    rho = 0.2 * np.abs(zd) ** 2 / f          # EDI field units (mV/km)/nT -> ohm-m
    ph = np.degrees(np.angle(zd))
    return rho, ph
