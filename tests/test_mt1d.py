# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from mt1d import app_res_phase, MU0

f = np.logspace(-3, 3, 25)

# 1. Homogeneous half-space: rho_a = rho, phase = 45 deg
for r in (1.0, 100.0, 5000.0):
    ra, ph = app_res_phase([r], [], f)
    assert np.allclose(ra, r, rtol=1e-10), r
    assert np.allclose(ph, 45.0, atol=1e-8), r
print("half-space: OK")

# 2. Splitting a half-space into identical layers changes nothing
ra, ph = app_res_phase([100, 100, 100], [300, 2000], f)
assert np.allclose(ra, 100, rtol=1e-9) and np.allclose(ph, 45, atol=1e-7)
print("identical layers: OK")

# 3. Two-layer asymptotes: high f -> rho1 ; low f -> rho2 (error must shrink monotonically)
for r1, r2 in ((10, 1000), (1000, 10)):
    ra, _ = app_res_phase([r1, r2], [500], np.array([1e7, 1e-5, 1e-7, 1e-9]))
    assert abs(ra[0] / r1 - 1) < 1e-3, ra[0]
    errs = np.abs(ra[1:] / r2 - 1)
    assert np.all(np.diff(errs) < 0) and errs[-1] < 1e-3, errs
print("two-layer asymptotes: OK")

# 4. Phase > 45 when resistivity decreases with depth, < 45 when it increases
_, ph = app_res_phase([1000, 10], [1000], f)
assert ph.max() > 45
_, ph = app_res_phase([10, 1000], [1000], f)
assert ph.min() < 45
print("phase sign rule: OK")

# 5. Perfect-conductor-like basement: Niblett-Bostick consistency, rho_a of
#    thin conductive layer over resistive basement ~ finite & positive
ra, ph = app_res_phase([100, 1, 100], [1000, 100], f)
assert np.all(np.isfinite(ra)) and np.all(ra > 0)
print("finite output: OK")

# 6. Independent check: direct Cagniard form for two layers at one frequency,
#    computed via the closed-form two-layer reflection coefficient.
rho1, rho2, h, fr = 50.0, 500.0, 800.0, 0.37
w = 2 * np.pi * fr
k1 = np.sqrt(1j * w * MU0 / rho1)
k2 = np.sqrt(1j * w * MU0 / rho2)
r = (k1 - k2) / (k1 + k2)          # reflection coefficient (E-field form)
Z_closed = (1j * w * MU0 / k1) * (1 + r * np.exp(-2 * k1 * h)) / (1 - r * np.exp(-2 * k1 * h))
ra_c = abs(Z_closed) ** 2 / (w * MU0)
ph_c = np.degrees(np.angle(Z_closed))
ra, ph = app_res_phase([rho1, rho2], [h], [fr])
assert np.isclose(ra[0], ra_c, rtol=1e-9) and np.isclose(ph[0], ph_c, atol=1e-7)
# limit check of the closed form itself: h -> 0 must give the lower half-space
Zc0 = (1j * w * MU0 / k1) * (1 + r) / (1 - r)
assert np.isclose(Zc0, 1j * w * MU0 / k2, rtol=1e-12)
print("closed-form two-layer match: OK")
print("ALL TESTS PASSED")
