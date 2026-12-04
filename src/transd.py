# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Trans-dimensional 1-D MT: prior, batched forward, reversible-jump MCMC (1-D Voronoi nuclei in log-depth).

Model: k nuclei (KMIN..KMAX) at positions u_i = log10(depth/m) in [UMIN, UMAX], each with value v_i = log10(rho) in [VMIN, VMAX].
Layer boundaries are midpoints between sorted nuclei; the top layer reaches the surface, the deepest is the half-space.
Prior: k ~ U{KMIN..KMAX}; positions iid U(UMIN,UMAX); values iid U(VMIN,VMAX).
Parallel tempering (optional): chains at temperatures `temps` (likelihood^(1/T)); adjacent pairs swap states every
`swap_every` iterations; only T=1 chains are kept.
Moves (one per iteration, equal probability): birth (new nucleus, position and value drawn from the prior), death (remove a
random nucleus), move (Gaussian step in position), value (Gaussian step in value). With births drawn from the prior and a
uniform prior on k, all four acceptance ratios reduce to the likelihood ratio (Bodin & Sambridge 2009, GJI 178, 1411-1436),
with out-of-bounds proposals and k outside [KMIN,KMAX] rejected. Correctness is checked by sampling the prior (no data).
"""
import numpy as np

MU0 = 4e-7 * np.pi
import os
KMIN, KMAX = 1, int(os.environ.get("MT_KMAX", 8))   # max layers; the paper's final run uses MT_KMAX=15
UMIN, UMAX = np.log10(20.0), np.log10(50000.0)
VMIN, VMAX = 0.0, 4.0
FREQ = np.geomspace(1e-3, 1e2, 30)
NF = len(FREQ)
SIG_LRA, SIG_PH = 0.03, 2.0
NOISE_SD = np.concatenate([np.full(NF, SIG_LRA), np.full(NF, SIG_PH)])
QDEPTH = np.geomspace(30.0, 30000.0, 16)          # depths (m) where log10 rho is reported (quantities of interest)
QU = np.log10(QDEPTH)
NQ = len(QDEPTH)


def layers_from_nuclei(u, v, k):
    """u,v (B,KMAX) with first k[b] active (any order). Returns sorted boundaries ub (B,KMAX-1) in log-depth
    (inactive = +inf) and layer values lv (B,KMAX) (inactive = value of deepest active layer)."""
    B, KX = u.shape
    act = np.arange(KX)[None, :] < k[:, None]
    us = np.where(act, u, np.inf)
    o = np.argsort(us, axis=1)
    us = np.take_along_axis(us, o, 1)
    vs = np.take_along_axis(np.where(act, v, np.nan), o, 1)
    last = vs[np.arange(B), k - 1]
    vs = np.where(np.isnan(vs), last[:, None], vs)
    ub = 0.5 * (us[:, :-1] + us[:, 1:])                  # inf where either neighbour inactive
    return ub, vs


def forward(u, v, k, freq=None):
    """Batched forward: returns (B, 2F) [log10 rho_a, phase deg]. Inactive layers repeat the half-space value and are
    given 1 m thickness at the base, which is exactly transparent (identical-layer invariance)."""
    f = FREQ if freq is None else freq
    ub, lv = layers_from_nuclei(u, v, k)
    zb = np.where(np.isfinite(ub), 10.0 ** np.minimum(ub, 30), np.nan)
    top = np.concatenate([np.zeros((u.shape[0], 1)), zb], 1)
    th = np.diff(np.concatenate([top, np.full((u.shape[0], 1), np.nan)], 1), axis=1)[:, :-1]  # (B,KMAX-1)
    th = np.where(np.isfinite(th), th, 1.0)
    rho = 10.0 ** lv
    w = 2 * np.pi * f
    kk = np.sqrt(1j * w[None, :, None] * MU0 / rho[:, None, :])
    Z0 = 1j * w[None, :, None] * MU0 / kk
    Z = Z0[:, :, -1]
    for j in range(lv.shape[1] - 2, -1, -1):
        t = np.tanh(kk[:, :, j] * th[:, j][:, None])
        Z = Z0[:, :, j] * (Z + Z0[:, :, j] * t) / (Z0[:, :, j] + Z * t)
    ra = np.abs(Z) ** 2 / (w[None, :] * MU0)
    return np.concatenate([np.log10(ra), np.degrees(np.angle(Z))], 1)


def qoi(u, v, k):
    """log10 rho at QDEPTH, (B,NQ)."""
    ub, lv = layers_from_nuclei(u, v, k)
    idx = (QU[None, :, None] > ub[:, None, :]).sum(2)     # layer index for each query depth
    return np.take_along_axis(lv, idx, 1)


def sample_prior(n, rng):
    k = rng.integers(KMIN, KMAX + 1, n)
    u = rng.uniform(UMIN, UMAX, (n, KMAX))
    v = rng.uniform(VMIN, VMAX, (n, KMAX))
    return u, v, k


def add_noise(d, rng, scale=1.0):
    return d + scale * NOISE_SD * rng.standard_normal(d.shape)


def loglik(pred, d):
    return -0.5 * np.sum(((pred - d) / NOISE_SD) ** 2, axis=-1)


def rjmcmc(d, rng, n_chain=4, n_iter=40000, burn=15000, thin=25, su=0.15, sv=0.25, use_data=True, temps=None, swap_every=5):
    """d (D,2F). Runs n_chain chains per dataset, vectorised. Returns qoi samples (D, n_keep*n_chain, NQ),
    k samples (D, n_keep*n_chain), split-Rhat on QoI (D,NQ) and on k (D,), acceptance per move type (4,)."""
    D = d.shape[0]
    if temps is None:
        temps = np.ones(n_chain)
    temps = np.asarray(temps, float)
    n_chain = len(temps)
    cold = np.where(temps == 1.0)[0]
    Tb = np.tile(temps, D)
    B = D * n_chain
    dd = np.repeat(d, n_chain, 0)
    u, v, k = sample_prior(B, rng)
    ll = loglik(forward(u, v, k), dd) if use_data else np.zeros(B)
    keep_q, keep_k = [], []
    acc = np.zeros(4); tries = np.zeros(4)
    rows = np.arange(B)
    for it in range(n_iter):
        mv = rng.integers(0, 4, B)
        u2, v2, k2 = u.copy(), v.copy(), k.copy()
        ok = np.ones(B, bool)
        # birth: add at slot k (inactive slots are unused)
        b = mv == 0
        ok &= ~(b & (k >= KMAX))
        bi = b & ok
        slot = np.minimum(k, KMAX - 1)
        u2[rows[bi], slot[bi]] = rng.uniform(UMIN, UMAX, bi.sum())
        v2[rows[bi], slot[bi]] = rng.uniform(VMIN, VMAX, bi.sum())
        k2[bi] += 1
        # death: remove random active nucleus, move last active into its slot
        de = mv == 1
        ok &= ~(de & (k <= KMIN))
        di = de & ok
        r = (rng.random(B) * k).astype(int)
        last = k - 1
        u2[rows[di], r[di]] = u[rows[di], last[di]]
        v2[rows[di], r[di]] = v[rows[di], last[di]]
        k2[di] -= 1
        # move position
        m = mv == 2
        r2 = (rng.random(B) * k).astype(int)
        newu = u[rows, r2] + su * rng.standard_normal(B)
        ok &= ~(m & ((newu < UMIN) | (newu > UMAX)))
        mi = m & ok
        u2[rows[mi], r2[mi]] = newu[mi]
        # change value
        c = mv == 3
        newv = v[rows, r2] + sv * rng.standard_normal(B)
        ok &= ~(c & ((newv < VMIN) | (newv > VMAX)))
        ci = c & ok
        v2[rows[ci], r2[ci]] = newv[ci]
        if use_data:
            ll2 = np.full(B, -np.inf)
            if ok.any():
                ll2[ok] = loglik(forward(u2[ok], v2[ok], k2[ok]), dd[ok])
        else:
            ll2 = np.where(ok, 0.0, -np.inf)
        a = np.log(rng.random(B)) < (ll2 - ll) / Tb
        for t in range(4):
            sel = mv == t
            tries[t] += sel.sum(); acc[t] += (a & sel).sum()
        u = np.where(a[:, None], u2, u); v = np.where(a[:, None], v2, v); k = np.where(a, k2, k); ll = np.where(a, ll2, ll)
        if n_chain > 1 and (temps > 1).any() and it % swap_every == 0:
            # parallel tempering: one random adjacent-temperature pair per dataset proposes to swap states
            order = np.argsort(temps, kind="stable")
            p = rng.integers(0, n_chain - 1, D)
            i1 = np.arange(D) * n_chain + order[p]; i2 = np.arange(D) * n_chain + order[p + 1]
            la = (1 / Tb[i1] - 1 / Tb[i2]) * (ll[i2] - ll[i1])
            sw = np.log(rng.random(D)) < la
            a1, a2 = i1[sw], i2[sw]
            u[a1], u[a2] = u[a2].copy(), u[a1].copy(); v[a1], v[a2] = v[a2].copy(), v[a1].copy()
            k[a1], k[a2] = k[a2].copy(), k[a1].copy(); ll[a1], ll[a2] = ll[a2].copy(), ll[a1].copy()
        if it >= burn and (it - burn) % thin == 0:
            keep_q.append(qoi(u, v, k).reshape(D, n_chain, NQ)[:, cold]); keep_k.append(k.reshape(D, n_chain)[:, cold].copy())
    n_chain = len(cold)
    Q = np.stack(keep_q, 0)                                   # (T,D,C,NQ) cold chains only
    Kk = np.stack(keep_k, 0).astype(float)
    def split_rhat(X):                                        # X (T,D,C,...) -> (D,...)
        T = X.shape[0]; h = T // 2
        ch = np.concatenate([X[:h], X[h:2 * h]], axis=2)
        W = ch.var(0, ddof=1).mean(1)
        Bv = h * ch.mean(0).var(1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.sqrt(((h - 1) / h * W + Bv / h) / W)
        return np.where(W > 1e-12, r, 1.0)
    rq = split_rhat(Q); rk = split_rhat(Kk)
    T = Q.shape[0]
    return (Q.transpose(1, 0, 2, 3).reshape(D, T * n_chain, NQ), Kk.transpose(1, 0, 2).reshape(D, -1),
            rq, rk, acc / np.maximum(tries, 1))
