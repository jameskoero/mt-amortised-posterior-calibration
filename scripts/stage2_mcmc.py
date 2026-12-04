# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Stage 2: trans-D parallel-tempered rjMCMC reference for one test set (or the field stations), in chunks, resumable."""
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sys, os, time, numpy as np
from transd import *
OUT, NAMES = sys.argv[1], sys.argv[2].split(",")
N_ITER, BURN = int(sys.argv[3]), int(sys.argv[4])
TEMPS = [float(t) for t in os.environ.get("MT_TEMPS", "1,1,1,1,1.8,3.2,5.6,10").split(",")]
T = np.load(f"{OUT}/testsets.npz")
CH = 25
for NAME in NAMES:
    d = T["field_d"] if NAME == "field" else T[f"{NAME}_d"]
    os.makedirs(f"{OUT}/mcmc_{NAME}", exist_ok=True)
    for c0 in range(0, len(d), CH):
        fn = f"{OUT}/mcmc_{NAME}/chunk_{c0:04d}.npz"
        try:
            os.close(os.open(fn + ".lock", os.O_CREAT | os.O_EXCL))   # claim this chunk (shared between processes)
        except FileExistsError:
            continue
        t = time.time()
        rng = np.random.default_rng([20261204, sum(map(ord, NAME)), c0])
        Q, K, rq, rk, acc = rjmcmc(d[c0:c0 + CH], rng, n_iter=N_ITER, burn=BURN, thin=25, temps=TEMPS)
        sel = np.linspace(0, Q.shape[1] - 1, 1000).astype(int)
        np.savez_compressed(fn, Q=Q[:, sel].astype(np.float32), K=K[:, sel].astype(np.int8), rq=rq, rk=rk, acc=acc)
        print(time.strftime("%H:%M:%S"), NAME, c0, f"{time.time()-t:.0f}s", "Rhat<1.1 frac", np.mean((rq.max(1) < 1.1) & (rk < 1.1)), flush=True)
print("DONE", NAMES, flush=True)
