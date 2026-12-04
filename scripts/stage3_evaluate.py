# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Stage 3: calibration metrics, hypothesis tests, tables and figures from stages 1-2 outputs."""
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sys, os, glob, json, numpy as np
from transd import NQ, QDEPTH, VMIN, VMAX
from scipy.stats import wasserstein_distance as w1
OUT = sys.argv[1]
LEVELS = [0.5, 0.8, 0.9, 0.95]
T = np.load(f"{OUT}/testsets.npz")
SCEN = ["A_in_prior", "B_smooth_GP", "C_fine_layering", "D_static_shift", "E_noise_x3"]
METH = ["reference", "flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout", "prior"]


def load_mcmc(name):
    fs = sorted(glob.glob(f"{OUT}/mcmc_{name}/chunk_*.npz"))
    Z = [np.load(f) for f in fs]
    return (np.concatenate([z["Q"] for z in Z]).astype(float), np.concatenate([z["rq"] for z in Z]),
            np.concatenate([z["rk"] for z in Z]), np.concatenate([z["K"] for z in Z]))


def boot(ind, rng, B=1000):
    per = ind.mean(1); bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(B)]
    return [float(per.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def metrics(S, truth, rng):
    m = {"coverage": {}}
    for lev in LEVELS:
        lo, hi = np.quantile(S, [(1 - lev) / 2, 1 - (1 - lev) / 2], axis=1)
        m["coverage"][str(lev)] = boot(((truth >= lo) & (truth <= hi)).astype(float), rng)
    al = np.linspace(0.05, 0.95, 19); dev = []
    for a in al:
        lo, hi = np.quantile(S, [(1 - a) / 2, 1 - (1 - a) / 2], axis=1); dev.append(abs(((truth >= lo) & (truth <= hi)).mean() - a))
    m["ecp_mad"] = float(np.mean(dev))
    # SBC: rank of truth among samples, randomised ties (QoI posteriors have atoms at layer values)
    lt = (S < truth[:, None, :]).sum(1); eq = (S == truth[:, None, :]).sum(1)
    ranks = (lt + rng.random(lt.shape) * (eq + 1)) / (S.shape[1] + 1)
    ks = []
    for j in range(NQ):
        r = np.sort(ranks[:, j]); n = len(r)
        ks.append(max(np.max(np.arange(1, n + 1) / n - r), np.max(r - np.arange(0, n) / n)))
    m["sbc_ks"] = float(np.mean(ks)); m["sbc_ks_crit5"] = float(1.36 / np.sqrt(len(truth)))
    # TARP with reference points drawn from the prior QoI marginal (uniform on [VMIN,VMAX]), distances in prior-sd units
    ref = rng.uniform(VMIN, VMAX, truth.shape); sd = (VMAX - VMIN) / np.sqrt(12)
    ds = np.linalg.norm((S - ref[:, None, :]) / sd, axis=2); dt = np.linalg.norm((truth - ref) / sd, axis=1)
    f = (ds < dt[:, None]).mean(1)
    m["tarp_mad"] = float(np.mean(np.abs(np.array([(f < a).mean() for a in al]) - al)))
    m["rmse"] = float(np.sqrt(np.mean((np.median(S, 1) - truth) ** 2)))
    m["width90"] = float(np.mean(np.quantile(S, .95, 1) - np.quantile(S, .05, 1)))
    return m


R = {"sets": {}}
for s in SCEN:
    truth = T[f"{s}_q"]
    Qr, rq, rk, K = load_mcmc(s)
    n = len(Qr); truth = truth[:n]
    ok = (rq.max(1) < 1.1) & (rk < 1.1)
    L = np.load(f"{OUT}/learned_{s}.npz")
    rng = np.random.default_rng(11)
    posts = {"reference": Qr, **{k: L[k][:n].astype(float) for k in L.files},
             "prior": rng.uniform(VMIN, VMAX, (n, 1000, NQ))}
    E = {"n": int(n), "ref_rhat_ok_frac": float(ok.mean()), "methods": {}}
    for m in METH:
        E["methods"][m] = metrics(posts[m], truth, np.random.default_rng(5))
        if m != "reference":
            sdr = Qr.std(1) + 1e-6
            E["methods"][m]["mean_dev_vs_ref_sd"] = float(np.mean(np.abs(np.median(posts[m], 1) - np.median(Qr, 1)) / sdr))
            E["methods"][m]["w1_vs_ref"] = float(np.mean([w1(posts[m][i, :, j], Qr[i, :, j]) for i in range(min(60, n)) for j in range(NQ)]))
    # sensitivity: reference metrics on converged datasets only
    E["reference_converged_only"] = metrics(Qr[ok], truth[ok], np.random.default_rng(5)) if ok.sum() > 20 else None
    R["sets"][s] = E
    print(s, "n", n, "ref Rhat ok %.3f" % ok.mean(), {m: round(E["methods"][m]["coverage"]["0.9"][0], 3) for m in METH}, flush=True)

# field
Qf, rqf, rkf, Kf = load_mcmc("field")
Lf = np.load(f"{OUT}/learned_field.npz"); names = list(T["field_names"])[:len(Qf)]
F = {"n": len(Qf), "ref_rhat_ok_frac": float(((rqf.max(1) < 1.1) & (rkf < 1.1)).mean()), "stations": {}}
wr = np.quantile(Qf, .95, 1) - np.quantile(Qf, .05, 1)
for m in Lf.files:
    S = Lf[m][:len(Qf)].astype(float)
    w = np.quantile(S, .95, 1) - np.quantile(S, .05, 1)
    ratio = w.mean(1) / wr.mean(1)
    F[m] = {"width_ratio_median": float(np.median(ratio)), "frac_ratio_in_0.67_1.5": float(np.mean((ratio >= 0.67) & (ratio <= 1.5))),
            "mean_dev_vs_ref_sd": float(np.mean(np.abs(np.median(S, 1) - np.median(Qf, 1)) / (Qf.std(1) + 1e-6)))}
F["reference_width90_mean"] = float(wr.mean())
F["reference_k_mean"] = float(Kf.mean())
R["field"] = F

# hypotheses
A = R["sets"]["A_in_prior"]["methods"]
H = {}
H["H2a"] = A["reference"]["sbc_ks"] < A["reference"]["sbc_ks_crit5"]
H["H2b"] = (A["flow_nsf"]["ecp_mad"] <= 0.02) and (A["flow_nsf"]["sbc_ks"] < A["flow_nsf"]["sbc_ks_crit5"])
cal = [m for m in ["flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout"] if A[m]["ecp_mad"] <= 0.02]
if cal:
    gaps = {m: {s: R["sets"][s]["methods"][m]["coverage"]["0.9"][0] - R["sets"][s]["methods"]["reference"]["coverage"]["0.9"][0]
                for s in SCEN[1:]} for m in cal}
    H["H2c"] = all(abs(g) <= 0.10 for gm in gaps.values() for g in gm.values()); H["H2c_gaps"] = gaps
else:
    H["H2c"] = "not testable: no learned estimator has ECP-MAD <= 0.02 in scenario A"
H["H2c_calibrated_in_A"] = cal
H["H2d"] = {m: F[m]["frac_ratio_in_0.67_1.5"] > 0.5 for m in Lf.files}
R["hypotheses"] = H
json.dump(R, open(f"{OUT}/results2.json", "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o))
print(json.dumps(H, indent=1, default=str))
