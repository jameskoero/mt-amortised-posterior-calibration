# Code for: Calibration of deep amortised posteriors for magnetotelluric inversion: a trans-dimensional Markov chain Monte Carlo benchmark under distribution shift and on field data
# James Koero, MIT licence
"""Deep amortised posterior estimators for the trans-D 1-D MT benchmark (PyTorch, CPU).

Targets: y = log10 rho at the 16 QoI depths, standardised. Inputs: standardised [log10 rho_a, phase].
 - NSF flow: conditional neural spline flow (zuko.flows.NSF), trained by maximum likelihood (neural posterior estimation).
 - Deep ensemble: 5 heteroscedastic MLPs (mean + log-variance, Gaussian NLL), each on a bootstrap resample; samples drawn
   from the equally weighted mixture (Lakshminarayanan et al. 2017).
 - Deep ensemble + conformal: as above with per-depth split-conformal scale factors on a held-out calibration set.
 - MC dropout: one MLP trained with MSE and dropout 0.1, sampled with dropout on (Gal & Ghahramani 2016).
"""
import numpy as np, torch, torch.nn as nn, time
import zuko

torch.set_num_threads(2)
Y_MU, Y_SD = 2.0, 4.0 / np.sqrt(12.0)


class Scaler:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
    def __call__(self, X):
        return torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)


def ty(Y):
    return torch.tensor((Y - Y_MU) / Y_SD, dtype=torch.float32)


def _loop(model, loss_fn, Xtr, Ytr, Xva, Yva, epochs, lr, bs=512, patience=8, seed=0, log=None):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, bad = np.inf, None, 0
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); l = loss_fn(model, Xtr[idx], Ytr[idx]); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_fn(model, Xva[i:i + 4096], Yva[i:i + 4096]).item() for i in range(0, len(Xva), 4096)]))
        sched.step(vl)
        if log: log(f"   epoch {ep} val {vl:.4f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); model.eval()
    return best, ep + 1


def mlp(din, dout, h=256, depth=3, p=0.0):
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.SiLU()] + ([nn.Dropout(p)] if p > 0 else [])
        d = h
    layers.append(nn.Linear(d, dout))
    return nn.Sequential(*layers)


def train_flow(Xtr, Ytr, Xva, Yva, epochs=50, seed=0, log=None):
    torch.manual_seed(seed)
    flow = zuko.flows.NSF(features=Ytr.shape[1], context=Xtr.shape[1], transforms=5, hidden_features=[256, 256])
    loss = lambda m, x, y: -m(x).log_prob(y).mean()
    best, ne = _loop(flow, loss, Xtr, Ytr, Xva, Yva, epochs, 1e-3, seed=seed, log=log)
    return flow, best, ne


def _trim():
    import gc, ctypes
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception: pass


def flow_sample(flow, X, ns):
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), 4):
            s = flow(X[i:i + 4]).sample((ns,))            # (ns, b, NQ)
            out.append(s.permute(1, 0, 2).numpy().astype(np.float32).copy())
            del s; _trim()
    return np.concatenate(out) * Y_SD + Y_MU


def gnll(m, x, y):
    o = m(x); mu, lv = o[:, :y.shape[1]], o[:, y.shape[1]:].clamp(-12, 6)
    return (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()


def train_ensemble(Xtr, Ytr, Xva, Yva, K=5, epochs=50, log=None):
    nets = []
    n = len(Xtr)
    for kk in range(K):
        torch.manual_seed(100 + kk)
        idx = torch.tensor(np.random.default_rng(100 + kk).integers(0, n, n))
        net = mlp(Xtr.shape[1], 2 * Ytr.shape[1])
        best, ne = _loop(net, gnll, Xtr[idx], Ytr[idx], Xva, Yva, epochs, 1e-3, seed=kk)
        if log: log(f"  ensemble member {kk}: val NLL {best:.4f}, epochs {ne}")
        nets.append(net)
    return nets


def ensemble_moments(nets, X):
    with torch.no_grad():
        o = torch.stack([n(X) for n in nets])            # (K,B,2Q)
    q = o.shape[2] // 2
    return o[:, :, :q].numpy(), np.exp(o[:, :, q:].clamp(-12, 6).numpy())


def ensemble_sample(nets, X, ns, rng, scale=None):
    mu, var = ensemble_moments(nets, X)                  # (K,B,Q)
    K, B, Q = mu.shape
    pick = rng.integers(0, K, (B, ns))
    m = np.take_along_axis(mu.transpose(1, 0, 2), pick[:, :, None], 1)
    s = np.sqrt(np.take_along_axis(var.transpose(1, 0, 2), pick[:, :, None], 1))
    if scale is not None:
        s = s * scale[None, None, :]
    return (m + s * rng.standard_normal((B, ns, Q))) * Y_SD + Y_MU


def conformal_scale(nets, Xca, Yca, level=0.9):
    """Per-depth factor c so that |y - mean| <= c * z_{(1+level)/2} * sd_mix holds at rate `level` on calibration data."""
    from scipy.stats import norm
    mu, var = ensemble_moments(nets, Xca)
    m = mu.mean(0); sd = np.sqrt(var.mean(0) + mu.var(0))
    s = np.abs(Yca.numpy() - m) / sd
    n = len(s); q = min(np.ceil((n + 1) * level) / n, 1.0)
    return np.quantile(s, q, axis=0) / norm.ppf(0.5 + level / 2)


def train_dropout(Xtr, Ytr, Xva, Yva, epochs=50, log=None):
    torch.manual_seed(7)
    net = mlp(Xtr.shape[1], Ytr.shape[1], p=0.1)
    best, ne = _loop(net, lambda m, x, y: ((m(x) - y) ** 2).mean(), Xtr, Ytr, Xva, Yva, epochs, 1e-3, seed=7)
    if log: log(f"  MC dropout: val MSE {best:.4f}, epochs {ne}")
    return net


def dropout_sample(net, X, ns):
    net.train()                                          # dropout on
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = X[i:i + 256]
            out.append(torch.stack([net(xb) for _ in range(ns)], 1).numpy())
    net.eval()
    return np.concatenate(out) * Y_SD + Y_MU
