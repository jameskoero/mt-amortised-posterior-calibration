# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Checks of the trans-dimensional model: forward agrees with the validated 1-D code, and the sampler recovers its prior."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from transd import *
from mt1d import app_res_phase
rng = np.random.default_rng(1)
u, v, k = sample_prior(200, rng); F = forward(u, v, k); ub, lv = layers_from_nuclei(u, v, k); md = 0
for i in range(200):
    nb = k[i] - 1; th = np.diff(np.concatenate([[0], 10 ** ub[i, :nb]]))
    ra, ph = app_res_phase(10 ** lv[i, :k[i]], th, FREQ)
    md = max(md, np.abs(F[i, :NF] - np.log10(ra)).max(), np.abs(F[i, NF:] - ph).max())
assert md < 1e-9, md
print("forward agreement: OK (max diff %.1e)" % md)
Q, K, rq, rk, acc = rjmcmc(np.zeros((20, 2 * NF)), rng, n_iter=20000, burn=2000, thin=20, use_data=False)
kf = np.bincount(K.ravel().astype(int), minlength=KMAX + 1)[KMIN:] / K.size
assert np.all(np.abs(kf - 1 / (KMAX - KMIN + 1)) < 0.01), kf
assert abs(Q.mean() - 2.0) < 0.02 and abs(Q.std() - 4 / np.sqrt(12)) < 0.02
print("prior recovery: OK", kf.round(3))
