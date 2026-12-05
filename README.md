# Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data

Code, pre-stated hypotheses and results for the paper

> **Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data**
> James Koero (ORCID [0009-0001-8314-2682](https://orcid.org/0009-0001-8314-2682)), preprint, 2026.

Four deep amortised posterior estimators for 1-D magnetotelluric (MT) inversion are compared with a parallel-tempered
reversible-jump (trans-dimensional) MCMC reference:

| Estimator | Implementation |
|---|---|
| Neural spline flow (NPE) | `zuko` NSF, 5 transforms |
| Deep ensemble | 5 heteroscedastic MLPs |
| Deep ensemble + split conformal | per-depth scale at 90 % |
| MC dropout | MLP, dropout 0.1 |

Calibration (coverage, ECP, SBC, TARP), accuracy and sharpness are measured on five simulated scenarios
(in-prior, smooth GP, fine layering, static shift, noise ×3) and on USGS Gabbs Valley field data.

**All benchmark test models are simulated** from fixed seeds. The field data are the USGS release
doi:[10.5066/P9GZ9Z56](https://doi.org/10.5066/P9GZ9Z56); see `data/README.md`. They are not redistributed here.

## Layout
```
src/        mt1d.py (validated 1-D forward), transd.py (trans-D model + rjMCMC), deep.py (PyTorch estimators), edi.py
scripts/    stage1_train.py, stage2_mcmc.py, stage3_evaluate.py, field_extra.py, make_tables2.py, make_figures.py, diag_ref.py
tests/      test_mt1d.py (analytic checks), test_transd.py (forward agreement + prior recovery)
results/    kmax15/ main results (prior 1-15 layers); kmax8/ first run (1-8 layers, paper appendix) + diagnostics/
paper/      LaTeX manuscript, tables, figures and TikZ diagram sources
PREREGISTRATION.md   hypotheses written before any result
```

## Reproduce
```bash
pip install -r requirements.txt
python3 tests/test_mt1d.py && python3 tests/test_transd.py
# field data: see data/README.md (puts gv*.edi in data/gabbs_valley/)
./run_all.sh                          # main run, MT_KMAX=15 (about 2.5 h on 2 CPU cores)
MT_KMAX=8 N_TEST=300 ./run_all.sh     # appendix run
```
Seeds: 20261204 (experiment). The maximum number of layers is set by the environment variable `MT_KMAX`. Large intermediate arrays (posterior samples, trained models) are regenerated, not stored.

## Cite
See `CITATION.cff`. Archived on Zenodo: release v1.0.0, doi:[10.5281/zenodo.24836251](https://doi.org/10.5281/zenodo.24836251).

## Licence
MIT (code). Field data: USGS release, cite Peacock et al. (2021).
