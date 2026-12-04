# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Stage 1: simulate training/test data, train deep estimators, draw learned-posterior samples. Hypotheses: PREREGISTRATION.md.
All benchmark data are simulated from the stated seeds; field data are USGS Gabbs Valley EDIs (doi:10.5066/P9GZ9Z56)."""
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sys, os, glob, json, time
import numpy as np, torch
from transd import *
import deep
from edi import read_edi, det_invariant

OUT = sys.argv[1]; N_TRAIN = int(sys.argv[2]); N_TEST = int(sys.argv[3]); NS = 1000
os.makedirs(OUT, exist_ok=True)
SEED = 20261204
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
streams = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(12)]
r_tr, r_va, r_ca, r_A, r_B, r_C, r_D, r_E, r_s1, r_s2, r_s3, r_s4 = streams


def sim(n, rng):
    u, v, k = sample_prior(n, rng)
    return qoi(u, v, k), add_noise(forward(u, v, k), rng)


log("simulate", N_TRAIN)
Ytr, Dtr = sim(N_TRAIN, r_tr); Yva, Dva = sim(20000, r_va); Yca, Dca = sim(10000, r_ca)
sc = deep.Scaler(Dtr)
Xtr, Xva, Xca = sc(Dtr), sc(Dva), sc(Dca)
Ttr, Tva, Tca = deep.ty(Ytr), deep.ty(Yva), deep.ty(Yca)

# ---------- test scenarios ----------
def scen_A(n, rng):
    u, v, k = sample_prior(n, rng); return qoi(u, v, k), add_noise(forward(u, v, k), rng)

def scen_B(n, rng):          # smooth Gaussian-process models on 40 nuclei (out of prior: k=40, correlated values)
    KX = 40; uu = np.linspace(UMIN, UMAX, KX); i = np.arange(KX)
    C = 0.7 ** 2 * np.exp(-0.5 * ((i[:, None] - i[None, :]) / 4.0) ** 2) + 1e-8 * np.eye(KX)
    v = np.clip(2.0 + rng.standard_normal((n, KX)) @ np.linalg.cholesky(C).T, 0.05, 3.95)
    u = np.tile(uu, (n, 1)); k = np.full(n, KX)
    return qoi(u, v, k), add_noise(forward(u, v, k), rng)

def scen_C(n, rng):          # fine layering: 15-30 layers (at or beyond the prior maximum MT_KMAX)
    KX = 30; k = rng.integers(15, KX + 1, n)
    u = rng.uniform(UMIN, UMAX, (n, KX)); v = rng.uniform(VMIN, VMAX, (n, KX))
    return qoi(u, v, k), add_noise(forward(u, v, k), rng)

def scen_D(n, rng):          # static shift of log10 rho_a, N(0, 0.15^2)
    q, d = scen_A(n, rng); d[:, :NF] += 0.15 * rng.standard_normal(n)[:, None]; return q, d

def scen_E(n, rng):          # noise three times the assumed level
    u, v, k = sample_prior(n, rng); return qoi(u, v, k), add_noise(forward(u, v, k), rng, scale=3.0)

SC = {"A_in_prior": scen_A(N_TEST, r_A), "B_smooth_GP": scen_B(N_TEST, r_B), "C_fine_layering": scen_C(N_TEST, r_C),
      "D_static_shift": scen_D(N_TEST, r_D), "E_noise_x3": scen_E(N_TEST, r_E)}

# ---------- field data ----------
FD, names, meta = [], [], {}
for p in sorted(glob.glob(os.path.join(os.environ.get("GV_EDI_DIR", str(ROOT / "data" / "gabbs_valley")), "gv*.edi"))):
    r = read_edi(p)
    if r is None: continue
    f, Z, V = r
    if f.min() > FREQ.min() or f.max() < FREQ.max(): continue
    rho, ph = det_invariant(f, Z); o = np.argsort(f)
    band = (f >= FREQ.min()) & (f <= FREQ.max())
    nm0 = os.path.basename(p)[:-4]
    if np.any((ph[band] <= 0) | (ph[band] >= 90)):      # 1-D applicability screen: determinant phase must stay in (0, 90) deg
        meta[nm0] = "excluded: determinant phase outside (0,90) deg in band"; continue
    FD.append(np.concatenate([np.interp(np.log(FREQ), np.log(f[o]), np.log10(rho[o])), np.interp(np.log(FREQ), np.log(f[o]), ph[o])]))
    nm = os.path.basename(p)[:-4]; names.append(nm); meta[nm] = [float(f.min()), float(f.max()), int(len(f))]
FD = np.array(FD)
log("field stations covering band:", len(FD))

np.savez(f"{OUT}/testsets.npz", **{f"{k}_q": v[0] for k, v in SC.items()}, **{f"{k}_d": v[1] for k, v in SC.items()},
         field_d=FD, field_names=np.array(names))
json.dump(meta, open(f"{OUT}/field_meta.json", "w"), indent=1)

# ---------- train ----------
t = time.time(); log("train NSF flow")
flow, best, ne = deep.train_flow(Xtr, Ttr, Xva, Tva, log=log)
log(f"flow: val NLL {best:.4f}, epochs {ne}, {time.time()-t:.0f}s")
t = time.time(); log("train deep ensemble")
nets = deep.train_ensemble(Xtr, Ttr, Xva, Tva, log=log); log(f"ensemble {time.time()-t:.0f}s")
cscale = deep.conformal_scale(nets, Xca, Tca)
t = time.time(); drop = deep.train_dropout(Xtr, Ttr, Xva, Tva, log=log); log(f"dropout {time.time()-t:.0f}s")
torch.save({"flow": flow.state_dict(), "nets": [n.state_dict() for n in nets], "drop": drop.state_dict(),
            "scaler_mu": sc.mu, "scaler_sd": sc.sd, "cscale": cscale}, f"{OUT}/models.pt")
json.dump({"seed": SEED, "n_train": N_TRAIN, "n_test": N_TEST, "flow_val_nll": best, "flow_epochs": ne,
           "conformal_scale": cscale.tolist()}, open(f"{OUT}/train_info.json", "w"), indent=1)

# ---------- learned posterior samples ----------
rs = np.random.default_rng(SEED + 1)
def learned(D):
    X = sc(D)
    return {"flow_nsf": deep.flow_sample(flow, X, NS),
            "deep_ensemble": deep.ensemble_sample(nets, X, NS, rs),
            "ensemble_conformal": deep.ensemble_sample(nets, X, NS, rs, scale=cscale),
            "mc_dropout": deep.dropout_sample(drop, X, NS)}
for name, (q, d) in list(SC.items()) + [("field", (None, FD))]:
    t = time.time(); L = learned(d); deep._trim()
    np.savez_compressed(f"{OUT}/learned_{name}.npz", **{k: v.astype(np.float32) for k, v in L.items()})
    log(f"samples {name} {time.time()-t:.0f}s")
log("DONE")
