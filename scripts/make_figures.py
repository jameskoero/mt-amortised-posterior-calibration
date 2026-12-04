# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Regenerate every data figure of the paper from the run outputs (plain matplotlib, no extra helpers).
Usage: RUN_DIR=run GV_EDI_DIR=data/gabbs_valley python3 scripts/make_figures.py   -> PNGs in paper/figures/"""
import sys, os, re, glob, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mcol
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from scipy.stats import binom
from transd import FREQ, NF, QDEPTH, sample_prior, forward, add_noise

RUN = os.environ.get("RUN_DIR", str(ROOT / "run")); OUT = ROOT / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
EDI = os.environ.get("GV_EDI_DIR", str(ROOT / "data" / "gabbs_valley"))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
def letter(ax, s, dx=-0.18): ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

T = np.load(f"{RUN}/testsets.npz"); R = json.load(open(f"{RUN}/results2.json"))
SCEN = ["A_in_prior", "B_smooth_GP", "C_fine_layering", "D_static_shift", "E_noise_x3"]
TIT = {"A_in_prior": "A: in-prior", "B_smooth_GP": "B: smooth GP", "C_fine_layering": "C: fine layering", "D_static_shift": "D: static shift", "E_noise_x3": "E: noise ×3"}
METH = ["reference", "flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout", "prior"]
ML = ["Trans-D MCMC", "Neural spline flow", "Deep ensemble", "Ens. + conformal", "MC dropout", "Prior"]
MC = {"reference": ("#000000", "o", "-"), "flow_nsf": ("#0072B2", "^", "-"), "deep_ensemble": ("#E69F00", "s", "--"),
      "ensemble_conformal": ("#009E73", "D", "-."), "mc_dropout": ("#CC79A7", "v", ":")}
LV = ["0.5", "0.8", "0.9", "0.95"]

# 1 coverage curves
fig, axs = plt.subplots(1, 5, figsize=(7.0, 2.4), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, s in zip(axs, SCEN):
    ax.plot([0.45, 1], [0.45, 1], color="0.75", lw=0.8, zorder=0)
    for m, (c, mk, ls) in MC.items():
        cv = [R["sets"][s]["methods"][m]["coverage"][l] for l in LV]
        ax.errorbar([float(l) for l in LV], [v[0] for v in cv], yerr=[[v[0] - v[1] for v in cv], [v[2] - v[0] for v in cv]],
                    color=c, marker=mk, ls=ls, ms=3.5, lw=1.0, capsize=1.5, label=ML[METH.index(m)])
    ax.set_title(TIT[s]); ax.set_xticks([0.5, 0.7, 0.9]); ax.set_xlim(0.45, 1.0); ax.set_ylim(0, 1.02); ax.set_xlabel("Nominal level")
axs[0].set_ylabel("Empirical coverage"); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.savefig(OUT / "fig_coverage2.png"); plt.close(fig)

# 2 scenario gallery
cols3 = ["#0072B2", "#E69F00", "#009E73"]; z = QDEPTH / 1000
fig, axs = plt.subplots(3, 5, figsize=(7.2, 5.6), sharex="row", sharey="row", gridspec_kw={"hspace": 0.45, "wspace": 0.08})
for j, s in enumerate(SCEN):
    q, d = T[f"{s}_q"], T[f"{s}_d"]
    for i in range(3):
        axs[0, j].step(q[i], z, where="mid", color=cols3[i], lw=1.1)
        axs[1, j].plot(FREQ, 10 ** d[i, :NF], color=cols3[i], lw=0.9, marker="o", ms=1.6)
        axs[2, j].plot(FREQ, d[i, NF:], color=cols3[i], lw=0.9, marker="o", ms=1.6)
    axs[0, j].set_title(TIT[s]); axs[0, j].set_xlabel("log$_{10}$ ρ"); axs[2, j].set_xlabel("Frequency (Hz)")
axs[0, 0].set_yscale("log"); axs[0, 0].invert_yaxis(); axs[1, 0].set_xscale("log"); axs[1, 0].set_yscale("log"); axs[2, 0].set_xscale("log")
axs[0, 0].set_ylabel("Depth (km)"); axs[1, 0].set_ylabel("ρ$_a$ (Ω m)"); axs[2, 0].set_ylabel("Phase (°)")
fig.savefig(OUT / "fig_scenarios.png"); plt.close(fig)

# 3 field data vs training range
rng = np.random.default_rng(7); u, v, k = sample_prior(20000, rng); Dp = add_noise(forward(u, v, k), rng); FD = T["field_d"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.3})
for ax, sl, lab in [(a, slice(0, NF), "Apparent resistivity (Ω m)"), (b, slice(NF, 2 * NF), "Phase (°)")]:
    tr = (lambda x: 10 ** x) if sl.start == 0 else (lambda x: x); lo, hi = np.quantile(Dp[:, sl], [.05, .95], 0)
    ax.fill_between(FREQ, tr(lo), tr(hi), color="0.85", lw=0, label="Training prior, 90 % range")
    for row in FD: ax.plot(FREQ, tr(row[sl]), color="#0072B2", lw=0.4, alpha=0.35)
    ax.plot(FREQ, tr(np.median(FD[:, sl], 0)), color="#0072B2", lw=1.8, label=f"Field stations (median of {len(FD)})")
    ax.set_xscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel(lab)
a.set_yscale("log"); h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
letter(a, "a"); letter(b, "b"); fig.savefig(OUT / "fig_field_data.png"); plt.close(fig)
print("field values inside training 90 pct range: %.3f" % np.mean((FD >= np.quantile(Dp, .05, 0)) & (FD <= np.quantile(Dp, .95, 0))))

# 4 field width ratio + profile, 5 station map
Zf = [np.load(f) for f in sorted(glob.glob(f"{RUN}/mcmc_field/chunk_*.npz"))]
Qf = np.concatenate([z["Q"] for z in Zf]).astype(float); Kf = np.concatenate([z["K"] for z in Zf]).astype(int)
Lf = np.load(f"{RUN}/learned_field.npz"); used = list(T["field_names"])
wref = (np.quantile(Qf, .95, 1) - np.quantile(Qf, .05, 1)).mean(1)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
a.axhspan(0.67, 1.5, color="0.92", zorder=0); a.axhline(1, color="0.6", lw=0.8); rj = np.random.default_rng(0)
for i, m in enumerate(["flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout"]):
    S = Lf[m][:len(Qf)].astype(float); r = (np.quantile(S, .95, 1) - np.quantile(S, .05, 1)).mean(1) / wref
    a.scatter(i + rj.uniform(-0.15, 0.15, len(r)), r, s=9, color=MC[m][0], alpha=0.6, lw=0); a.plot([i - .25, i + .25], [np.median(r)] * 2, color=MC[m][0], lw=2)
a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(["Flow", "Ensemble", "Ens. +\nconformal", "MC\ndropout"])
a.yaxis.set_minor_formatter(NullFormatter()); a.set_yticks([0.1, 0.3, 1, 3, 5]); a.set_yticklabels(["0.1", "0.3", "1", "3", "5"]); a.set_ylabel("90 % width / reference width")
a.set_title(f"Learned width relative to MCMC, {len(Qf)} stations")
j = int(np.argsort(wref)[len(wref) // 2])
for m in ["reference", "flow_nsf", "deep_ensemble"]:
    S = Qf[j] if m == "reference" else Lf[m][j].astype(float); c = MC[m][0]
    b.fill_betweenx(z, np.quantile(S, .05, 0), np.quantile(S, .95, 0), color=c, alpha=0.15, lw=0)
    b.plot(np.median(S, 0), z, color=c, ls=MC[m][2], lw=1.2, label=ML[METH.index(m)])
b.set_yscale("log"); b.invert_yaxis(); b.set_xlabel("log$_{10}$ resistivity (Ω m)"); b.set_ylabel("Depth (km)"); b.set_title(f"Station {used[j]}")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7); letter(a, "a"); letter(b, "b"); fig.savefig(OUT / "fig_field2.png"); plt.close(fig)

def dms(s):
    p = [float(x) for x in s.split(":")]; sg = -1 if s.strip().startswith("-") else 1; return sg * (abs(p[0]) + p[1] / 60 + p[2] / 3600)
meta = json.load(open(f"{RUN}/field_meta.json")); pts = {}
for p in sorted(glob.glob(os.path.join(EDI, "gv*.edi"))):
    txt = open(p, errors="ignore").read(); la = re.search(r"\bLAT\s*=\s*([-\d:.]+)", txt); lo_ = re.search(r"\bLON\s*=\s*([-\d:.]+)", txt)
    if la and lo_: pts[os.path.basename(p)[:-4]] = (dms(lo_.group(1)), dms(la.group(1)))
if pts:
    st = {nm: ("used" if nm in used else ("phase" if nm in meta else "band")) for nm in pts}
    kmode = np.array([np.bincount(kk, minlength=16).argmax() for kk in Kf]); Kmax = int(Kf.max())
    Sf = Lf["flow_nsf"][:len(Qf)].astype(float); wr = (np.quantile(Sf, .95, 1) - np.quantile(Sf, .05, 1)).mean(1) / wref
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"wspace": 0.42})
    for ax, vals, cmap, norm, lab in [(axs[0], kmode, "viridis", mcol.BoundaryNorm(np.arange(0.5, max(Kmax, 8) + 1.5), 256), "Most probable layer count"),
                                      (axs[1], wr, "RdBu_r", mcol.LogNorm(vmin=1 / 3, vmax=3), "Flow / reference 90 % width")]:
        for nm, (x, y) in pts.items():
            if st[nm] == "phase": ax.scatter(x, y, s=22, facecolor="none", edgecolor="0.4", lw=0.8)
            elif st[nm] == "band": ax.scatter(x, y, s=18, marker="x", color="0.6", lw=0.8)
        sc = ax.scatter([pts[n][0] for n in used], [pts[n][1] for n in used], c=vals, cmap=cmap, norm=norm, s=26, edgecolor="k", lw=0.3)
        cb = fig.colorbar(sc, ax=ax, shrink=0.85); cb.set_label(lab)
        if ax is axs[0]: cb.set_ticks(list(range(1, max(Kmax, 8) + 1, 2)))
        if ax is axs[1]: cb.ax.yaxis.set_minor_formatter(NullFormatter()); cb.set_ticks([1 / 3, 0.5, 1, 2, 3]); cb.set_ticklabels(["0.33", "0.5", "1", "2", "3"])
        ax.set_xlabel("Longitude (°)"); ax.set_aspect(1 / np.cos(np.radians(38.6))); ax.margins(0.06); ax.ticklabel_format(useOffset=False)
    axs[0].set_ylabel("Latitude (°)")
    axs[0].legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="0.4", label="Excluded: phase"), Line2D([], [], marker="x", ls="", color="0.6", label="Excluded: band")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    letter(axs[0], "a"); letter(axs[1], "b"); fig.savefig(OUT / "fig_station_map.png"); plt.close(fig)

# 6 calibration heatmap
C90 = np.array([[100 * R["sets"][s]["methods"][m]["coverage"]["0.9"][0] - 90 for s in SCEN] for m in METH])
ECP = np.array([[R["sets"][s]["methods"][m]["ecp_mad"] for s in SCEN] for m in METH])
fmt = lambda v: f"{int(round(v)):+d}" if round(v) != 0 else "0"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.55})
im = a.imshow(C90, cmap="RdBu_r", norm=mcol.TwoSlopeNorm(vcenter=0, vmin=min(-65, C90.min()), vmax=max(15, C90.max())), aspect="auto")
im2 = b.imshow(ECP, cmap="viridis_r", aspect="auto", vmin=0, vmax=0.4)
for i in range(6):
    for jj in range(5):
        a.text(jj, i, fmt(C90[i, jj]), ha="center", va="center", fontsize=7, color="white" if abs(C90[i, jj]) > 35 else "black")
        b.text(jj, i, f"{ECP[i, jj]:.2f}", ha="center", va="center", fontsize=7, color="white" if ECP[i, jj] > 0.2 else "black")
fig.colorbar(im, ax=a, shrink=0.9).set_label("90 % coverage − 90 (points)"); fig.colorbar(im2, ax=b, shrink=0.9).set_label("ECP-MAD (0 = calibrated)")
for ax in (a, b):
    ax.set_xticks(range(5)); ax.set_xticklabels(list("ABCDE")); ax.set_xlabel("Scenario"); ax.set_yticks(range(6)); ax.set_yticklabels(ML)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
b.set_yticklabels([]); a.set_title("90 % interval coverage error"); b.set_title("Calibration error over all levels")
fig.savefig(OUT / "fig_calib_heatmap.png"); plt.close(fig)

# 7 coverage vs sharpness
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, s in zip(axs, SCEN):
    ax.axhline(90, color="0.6", ls="--", lw=0.8)
    for m, (col, mk, _) in MC.items():
        x = R["sets"][s]["methods"][m]["width90"]; cv = R["sets"][s]["methods"][m]["coverage"]["0.9"]
        ax.errorbar(x, 100 * cv[0], yerr=[[100 * (cv[0] - cv[1])], [100 * (cv[2] - cv[0])]], color=col, marker=mk, ms=5, lw=0.8, capsize=1.5, label=ML[METH.index(m)])
    ax.set_title(TIT[s]); ax.set_xlim(0, 3.1); ax.set_xticks([0, 1, 2, 3]); ax.set_xlabel("90 % width")
axs[0].set_ylabel("90 % coverage (%)"); axs[0].set_ylim(20, 102); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=7); fig.savefig(OUT / "fig_sharpness.png"); plt.close(fig)

# 8 SBC rank histograms (scenario A)
tq = T["A_in_prior_q"]; QA = np.concatenate([np.load(f)["Q"] for f in sorted(glob.glob(f"{RUN}/mcmc_A_in_prior/chunk_*.npz"))]).astype(np.float32)
LA = np.load(f"{RUN}/learned_A_in_prior.npz"); rr = np.random.default_rng(5)
def ranks(S):
    lt = (S < tq[:, None, :]).sum(1); eq = (S == tq[:, None, :]).sum(1); return ((lt + rr.random(lt.shape) * (eq + 1)) / (S.shape[1] + 1)).ravel()
RK = {"reference": ranks(QA), **{m: ranks(LA[m].astype(np.float32)) for m in ["flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout"]}}
nb = 20; N = len(RK["reference"]); lo99, hi99 = binom.ppf([0.005, 0.995], N, 1 / nb) / N * nb
SHORT = {"reference": "Trans-D MCMC", "flow_nsf": "Flow", "deep_ensemble": "Ensemble", "ensemble_conformal": "Ens. + conf.", "mc_dropout": "MC dropout"}
fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.3), sharey=True, gridspec_kw={"wspace": 0.12}); ymax = 0
for i, (ax, m) in enumerate(zip(axs, SHORT)):
    hgt, edges = np.histogram(RK[m], bins=nb, range=(0, 1)); hgt = hgt / N * nb; ymax = max(ymax, hgt.max())
    ax.axhspan(lo99, hi99, color="0.88", lw=0); ax.bar(edges[:-1], hgt, width=1 / nb, align="edge", color=MC[m][0], edgecolor="white", lw=0.4)
    ax.axhline(1, color="0.4", lw=0.7); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("Rank"); ax.set_title(r"$\bf{" + "abcde"[i] + r"}$  " + SHORT[m])
axs[0].set_ylabel("Density"); axs[0].set_ylim(0, ymax * 1.08); fig.savefig(OUT / "fig_sbc_ranks.png"); plt.close(fig)
print("figures written to", OUT)
