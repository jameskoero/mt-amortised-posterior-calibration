<p align="center">
  <img src="docs/assets/banner.png" alt="Calibration of deep amortised posteriors for magnetotelluric inversion" width="100%">
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24836251"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24836251.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/jameskoero/mt-amortised-posterior-calibration/actions/workflows/tests.yml"><img src="https://github.com/jameskoero/mt-amortised-posterior-calibration/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/preprint-ESS%20Open%20Archive%20(in%20moderation)-lightgrey" alt="Preprint status">
  <a href="https://orcid.org/0009-0001-8314-2682"><img src="https://img.shields.io/badge/ORCID-0009--0001--8314--2682-A6CE39?logo=orcid&logoColor=white" alt="ORCID"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/zuko-1.6-5A4FCF" alt="zuko">
  <img src="https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/Matplotlib-3.11-11557C" alt="Matplotlib">
  <img src="https://img.shields.io/badge/LaTeX-TikZ-008080?logo=latex&logoColor=white" alt="LaTeX">
</p>

<p align="center">
  <b>Bayesian inversion</b> · <b>reversible-jump MCMC</b> · <b>normalising flows</b> · <b>deep ensembles</b> · <b>conformal prediction</b> · <b>simulation-based calibration</b> · <b>magnetotellurics</b>
</p>

---

Code, pre-stated hypotheses and results for the paper

> **Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data**<br>
> James Koero, Independent researcher, Kisumu, Kenya · 2026 · preprint submitted to ESS Open Archive

## Contents
- [Overview](#overview)
- [Key results](#key-results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Reproducing the paper](#reproducing-the-paper)
- [Data](#data)
- [Pre-stated hypotheses](#pre-stated-hypotheses)
- [Citation](#citation)
- [Use of generative AI](#use-of-generative-ai)
- [License](#license)
- [Contact](#contact)

## Overview
Deep-learning inversion of magnetotelluric (MT) data increasingly reports uncertainty, but these uncertainties are rarely checked against an exact Bayesian posterior. This repository benchmarks four deep amortised posterior estimators for 1-D MT inversion against a **parallel-tempered reversible-jump (trans-dimensional) MCMC reference** that samples the number of layers.

| Estimator | Implementation |
|---|---|
| Neural spline flow (NPE) | `zuko` NSF, 5 transforms |
| Deep ensemble | 5 heteroscedastic MLPs |
| Deep ensemble + split conformal | per-depth scale at 90 % |
| MC dropout | MLP, dropout 0.1 |

All methods share one trans-dimensional prior (1–15 layers). Calibration of log-resistivity at 16 depths is measured by expected coverage (ECP), simulation-based calibration (SBC) and TARP on **200 simulated test models** in each of five scenarios (in-prior, smooth GP, fine layering, static shift, noise ×3), then applied to **44 stations of the USGS Gabbs Valley survey** (Nevada).

<p align="center"><img src="docs/assets/workflow.png" alt="Study design" width="85%"></p>

## Key results
In-prior (scenario A, 200 simulated models, 16 depths). SBC 5 % critical value: 0.096.

| Method | 90 % coverage | ECP-MAD | SBC KS | RMSE | Mean 90 % width |
|---|---|---|---|---|---|
| Trans-D MCMC (reference) | 88.2 % | 0.011 | 0.055 | 0.623 | 1.38 |
| Neural spline flow | 91.0 % | 0.025 | 0.068 | 0.672 | 1.75 |
| Deep ensemble | 91.8 % | 0.060 | 0.106 | 0.663 | 1.92 |
| Ensemble + conformal | 88.7 % | 0.020 | 0.092 | 0.662 | 1.67 |
| MC dropout | 48.9 % | 0.233 | 0.257 | 0.621 | 0.50 |

- **Under shift**, every method loses coverage under static shift and threefold noise, and learned estimators lose less than the exact posterior of the assumed model because their intervals are wider.
- **On field data**, the flow's 90 % intervals are a median 1.10× the reference's width and within a factor 1.5 at 41 of 44 stations.
- A first run with an 8-layer prior, whose field posteriors sat at the layer limit, is kept in full (`results/kmax8/`, paper appendix).

<p align="center"><img src="docs/assets/hypotheses.png" alt="Outcome of the pre-stated hypotheses" width="85%"></p>

All numbers come from `results/kmax15/results2.json` and are reproduced by the code below.

## Repository structure
```
├── src/                 core library
│   ├── mt1d.py          1-D MT forward model (Wait recursion), validated analytically
│   ├── transd.py        trans-dimensional model + parallel-tempered rjMCMC
│   ├── deep.py          PyTorch estimators: flow, ensemble, conformal, MC dropout
│   └── edi.py           EDI reader for field data
├── scripts/             pipeline
│   ├── stage1_train.py      simulate, train estimators, sample test sets
│   ├── stage2_mcmc.py       reference MCMC (parallel workers, chunked)
│   ├── stage3_evaluate.py   coverage, ECP, SBC, TARP, hypotheses
│   ├── field_extra.py       field-data summaries
│   ├── make_tables2.py      LaTeX tables
│   ├── make_figures.py      data figures
│   └── diag_ref.py          reference-sampler diagnostics
├── tests/               test_mt1d.py, test_transd.py (run in CI)
├── results/
│   ├── kmax15/          main results (prior 1–15 layers)
│   └── kmax8/           first run (1–8 layers) + diagnostics/
├── paper/               manuscript (LaTeX, PDF, GJI version), figures, tables, TikZ sources
├── data/README.md       how to obtain the USGS field data
├── PREREGISTRATION.md   hypotheses written before any result
├── run_all.sh           full reproduction
├── CITATION.cff         citation metadata
└── requirements.txt     pinned versions used for the paper
```

## Installation
```bash
git clone https://github.com/jameskoero/mt-amortised-posterior-calibration.git
cd mt-amortised-posterior-calibration
pip install -r requirements.txt
python3 tests/test_mt1d.py && python3 tests/test_transd.py
```
Tested with Python 3.13 on CPU. No GPU is needed.

## Reproducing the paper
```bash
# 1. field data (see data/README.md): puts gv*.edi in data/gabbs_valley/
# 2. main run, prior 1-15 layers, 200 test models per scenario
./run_all.sh                          # about 2.5 h on 2 CPU cores (measured)
# 3. appendix run, prior 1-8 layers
MT_KMAX=8 N_TEST=300 ./run_all.sh
```
- Experiment seed: `20261204`. The prior maximum is set by `MT_KMAX`.
- Large intermediate arrays (posterior samples, trained networks) are regenerated rather than stored.
- `run_all.sh` ends by rebuilding the tables, figures and `paper/manuscript.pdf`.

## Data
- **Simulated:** every benchmark test model is simulated from fixed seeds and labelled as such.
- **Field:** USGS magnetotelluric data from Gabbs Valley, Nevada (Peacock et al., 2021, doi:[10.5066/P9GZ9Z56](https://doi.org/10.5066/P9GZ9Z56)). Not redistributed here; see `data/README.md`.

## Pre-stated hypotheses
`PREREGISTRATION.md` holds the four hypotheses (H2a–H2d) and their pass criteria, written before any result was computed. They were not changed after the prior was widened from 8 to 15 layers, and both runs are reported.

## Citation
If you use this code, please cite the software archive (and the paper once its preprint link is available):

```bibtex
@software{koero2026mtcalibration,
  author    = {Koero, James},
  title     = {Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24836251},
  url       = {https://doi.org/10.5281/zenodo.24836251}
}
```
GitHub's **"Cite this repository"** button gives the same record from `CITATION.cff`.

## Use of generative AI
This work used Claude (Anthropic; model Claude Opus 5.5) under the author's direction to generate code, run analyses, produce figures and draft text. The author chose the research question and data, approved the hypotheses and reviewed the results. Full statement: Acknowledgements section of `paper/manuscript.pdf`.

## License
Code: [MIT](LICENSE). Field data: USGS release; cite Peacock et al. (2021).

## Contact
James Koero · [ORCID 0009-0001-8314-2682](https://orcid.org/0009-0001-8314-2682) · [GitHub @jameskoero](https://github.com/jameskoero)<br>
Questions and bug reports: please open an [issue](https://github.com/jameskoero/mt-amortised-posterior-calibration/issues).
