# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Diagnose the reference sampler's in-prior under-coverage (86 % at nominal 90 %).
mode 'weak'  : noise x5 in both data and likelihood -> broad, easy-to-mix posteriors. Coverage ~90 % => mixing problem.
mode 'notemp': nominal noise, 4 chains all at T=1 (no tempering), same iterations -> shows what tempering adds.
mode 'k1'    : prior restricted to k=1 (half-space): posterior is 1-D and is computed exactly on a grid; compares sampler vs exact."""
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sys, json, numpy as np
import transd
from transd import *
mode = sys.argv[1]; N = int(sys.argv[2]); out = sys.argv[3]
rng = np.random.default_rng(20261205)
if mode == "weak":
    transd.NOISE_SD = transd.NOISE_SD * 5
if mode == "k1":
    transd.KMIN, transd.KMAX = 1, 1
u, v, k = transd.sample_prior(N, rng)
d = transd.add_noise(transd.forward(u, v, k), rng)
truth = transd.qoi(u, v, k)
temps = [1, 1, 1, 1] if mode == "notemp" else [1, 1, 1, 1, 1.8, 3.2, 5.6, 10]
Q, K, rq, rk, acc = transd.rjmcmc(d, rng, n_iter=50000, burn=20000, thin=25, temps=temps)
lo, hi = np.quantile(Q, [.05, .95], 1); ind = ((truth >= lo) & (truth <= hi)).mean(1)
bs = [ind[rng.integers(0, N, N)].mean() for _ in range(2000)]
res = {"mode": mode, "n": N, "cov90": float(ind.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
       "rhat_ok": float(np.mean((rq.max(1) < 1.1) & (rk < 1.1)))}
if mode == "k1":
    # exact posterior of v on a fine grid (u irrelevant for a half-space), compare quantiles with the sampler
    vg = np.linspace(VMIN, VMAX, 4001); dev = []
    for i in range(N):
        pr = transd.forward(np.zeros((len(vg), 1)), vg[:, None], np.ones(len(vg), int))
        lp = transd.loglik(pr, d[i]); w = np.exp(lp - lp.max()); c = np.cumsum(w); c /= c[-1]
        qe = np.interp([.05, .5, .95], c, vg); qs = np.quantile(Q[i, :, 0], [.05, .5, .95])
        dev.append(np.abs(qe - qs).max())
    res["k1_max_quantile_error"] = float(np.max(dev)); res["k1_median_quantile_error"] = float(np.median(dev))
json.dump(res, open(out, "w"), indent=1); print(res)
