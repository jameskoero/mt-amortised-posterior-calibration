# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
import sys, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import json
R = json.load(open(os.environ.get("RUN_DIR", str(ROOT / "run")) + "/results2.json"))
FX = json.load(open(os.environ.get("RUN_DIR", str(ROOT / "run")) + "/field_extra.json"))
NAMES = {"A_in_prior": "A: in-prior", "B_smooth_GP": "B: smooth GP (out of prior)", "C_fine_layering": "C: fine layering (out of prior)",
         "D_static_shift": "D: static shift", "E_noise_x3": "E: noise $\\times$3"}
LAB = {"reference": "Trans-D MCMC reference", "flow_nsf": "Neural spline flow", "deep_ensemble": "Deep ensemble",
       "ensemble_conformal": "Deep ensemble + conformal", "mc_dropout": "MC dropout", "prior": "Prior"}
sets = list(NAMES)
SUF = os.environ.get("TAB_SUFFIX", "")  # e.g. "_k8" for the appendix tables
with open(str(ROOT / "paper" / "tables") + f"/tab_main2{SUF}.tex", "w") as f:
    for s in sets:
        f.write(f"\\textit{{{NAMES[s]}}} & & & & & & & \\\\\n")
        for m in LAB:
            x = R["sets"][s]["methods"][m]; c = x["coverage"]
            f.write(f"{LAB[m]} & {100*c['0.5'][0]:.1f} & {100*c['0.9'][0]:.1f} [{100*c['0.9'][1]:.1f}, {100*c['0.9'][2]:.1f}] & "
                    f"{x['ecp_mad']:.3f} & {x['tarp_mad']:.3f} & {x['sbc_ks']:.3f} & {x['rmse']:.3f} & {x['width90']:.2f} \\\\\n")
        if s != sets[-1]: f.write("\\midrule\n")
    f.write("\\bottomrule")
F = R["field"]
with open(str(ROOT / "paper" / "tables") + f"/tab_field2{SUF}.tex", "w") as f:
    rows = [m for m in ["flow_nsf", "deep_ensemble", "ensemble_conformal", "mc_dropout"]]
    for m in rows:
        f.write(f"{LAB[m]} & {F[m]['width_ratio_median']:.2f} & {round(F[m]['frac_ratio_in_0.67_1.5']*F['n'])} / {F['n']} & "
                f"{FX[m]['median_dev_sd_floor0.05']:.2f} & {100*FX[m]['frac_ref_median_inside_learned_90']:.1f} \\\\\n")
    f.write("\\bottomrule")
print("tables written")
