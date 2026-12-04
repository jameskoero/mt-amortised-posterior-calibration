# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""1-D magnetotelluric forward model (Wait recursion), e^{i w t} convention."""
import numpy as np

MU0 = 4e-7 * np.pi


def impedance(rho, thick, freq):
    """Surface impedance Z for a layered earth.

    rho   : (N,) layer resistivities in ohm-m (last = basement half-space)
    thick : (N-1,) layer thicknesses in m
    freq  : (F,) frequencies in Hz
    """
    rho = np.asarray(rho, float)
    thick = np.asarray(thick, float)
    w = 2 * np.pi * np.atleast_1d(np.asarray(freq, float))
    sigma = 1.0 / rho
    N = len(rho)
    k = np.sqrt(1j * w[:, None] * MU0 * sigma[None, :])  # (F,N)
    Z0 = 1j * w[:, None] * MU0 / k                        # intrinsic impedance
    Z = Z0[:, -1].copy()
    for j in range(N - 2, -1, -1):
        t = np.tanh(k[:, j] * thick[j])
        Z = Z0[:, j] * (Z + Z0[:, j] * t) / (Z0[:, j] + Z * t)
    return Z


def app_res_phase(rho, thick, freq):
    """Apparent resistivity (ohm-m) and phase (degrees)."""
    w = 2 * np.pi * np.atleast_1d(np.asarray(freq, float))
    Z = impedance(rho, thick, freq)
    return np.abs(Z) ** 2 / (w * MU0), np.degrees(np.angle(Z))
