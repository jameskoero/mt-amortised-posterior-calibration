# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Field-data extras: median deviation (sd floor 0.05), reference median inside learned 90% interval, layer count at cap."""
import sys, os, glob, json, numpy as np
OUT = sys.argv[1]; KMAX = int(os.environ.get("MT_KMAX", 8))
fs = sorted(glob.glob(f"{OUT}/mcmc_field/chunk_*.npz"))
Q = np.concatenate([np.load(f)["Q"] for f in fs]); K = np.concatenate([np.load(f)["K"] for f in fs])
L = np.load(f"{OUT}/learned_field.npz")
med = np.median(Q, 1); sd = np.maximum(Q.std(1), 0.05)
modes = [np.bincount(k.astype(int)).argmax() for k in K]
X = {"n_stations": int(len(Q)), "kmax": KMAX,
     f"ref_frac_samples_kmax": float((K == KMAX).mean()),
     "stations_with_kmax_mode": int(sum(m == KMAX for m in modes)),
     "ref_k_mean": float(K.mean())}
for m in L.files:
    S = L[m][:len(Q)]
    lo, hi = np.quantile(S, .05, 1), np.quantile(S, .95, 1)
    X[m] = {"median_dev_sd_floor0.05": float(np.median(np.abs(np.median(S, 1) - med) / sd)),
            "frac_ref_median_inside_learned_90": float(((med >= lo) & (med <= hi)).mean())}
json.dump(X, open(f"{OUT}/field_extra.json", "w"), indent=1); print(json.dumps(X, indent=1))
