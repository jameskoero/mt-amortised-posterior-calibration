# Pre-stated hypotheses (written 2026-12-03, before any result of experiment 2 was computed)

Experiment 2: trans-dimensional (reversible-jump, parallel-tempered) MCMC reference; deep amortised estimators
(conditional neural spline flow; heteroscedastic deep ensemble, with and without split-conformal rescaling; MC dropout);
targets log10 rho at 16 fixed depths; five scenarios (A in-prior, B smooth GP models, C fine layering beyond the prior's
maximum number of layers, D static shift, E noise x3); 59 USGS Gabbs Valley field stations (doi:10.5066/P9GZ9Z56).

- **H2a (implementation check).** In scenario A the trans-D reference passes SBC: its mean KS statistic over the 16 depths
  is below the single-test 5 % critical value 1.36/sqrt(n). Falsified if not.
- **H2b (deep flow in-prior).** In scenario A the NSF flow is calibrated: its ECP-MAD is <= 0.02 and its SBC mean KS is below
  the same critical value. Falsified if either fails.
- **H2c (shift).** In every scenario B-E, the nominal-90 % coverage of each learned estimator that is calibrated in A
  (ECP-MAD <= 0.02) lies within +/-10 percentage points of the trans-D reference's coverage. Falsified if any such
  estimator in any of B-E differs by more than 10 points. (If no learned estimator is calibrated in A, H2c is not testable
  and is reported as such.)
- **H2d (field).** On the field stations, the mean 90 % interval width of each learned estimator lies within a factor of
  1.5 of the reference's (ratio in [0.67, 1.5]) at a majority of stations. Falsified otherwise.

All outcomes will be reported whichever way they come out.
