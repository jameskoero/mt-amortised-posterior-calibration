#!/usr/bin/env bash
# Full reproduction. Main paper: MT_KMAX=15, 200 test models per scenario (measured about 2.5 h on 2 CPU cores).
# Appendix (first run): MT_KMAX=8 N_TEST=300 ./run_all.sh
set -euo pipefail
export MT_KMAX=${MT_KMAX:-15}
export RUN_DIR=${RUN_DIR:-run_k${MT_KMAX}}
N_TEST=${N_TEST:-200}
python3 tests/test_mt1d.py
python3 tests/test_transd.py
python3 scripts/stage1_train.py "$RUN_DIR" 100000 "$N_TEST" &
S=A_in_prior,B_smooth_GP,C_fine_layering,D_static_shift,E_noise_x3,field
until [ -f "$RUN_DIR/testsets.npz" ]; do sleep 10; done; sleep 5   # stage 2 needs the test sets from stage 1
python3 scripts/stage2_mcmc.py "$RUN_DIR" $S 50000 20000 &   # two workers share the chunks
sleep 5; python3 scripts/stage2_mcmc.py "$RUN_DIR" $S 50000 20000 &
wait
python3 scripts/stage3_evaluate.py "$RUN_DIR"
python3 scripts/field_extra.py "$RUN_DIR"
python3 scripts/make_tables2.py
python3 scripts/make_figures.py
(cd paper && latexmk -pdf manuscript.tex)
