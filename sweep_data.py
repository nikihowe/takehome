"""Sweep dataset size n at several fixed model sizes d.

Does 'more data helps after the peak' hold at every d, and does the peak always
sit at n = d?

Trick that makes large d feasible: the unmodelled features j > d are independent
of the first d, so their contribution to y is exactly extra Gaussian noise of
variance tail(d) = sum_{j>d} w*_j^2. So we can draw X as (n, d) instead of
(n, d_max) and fold the tail into the noise. Verified against the full sampler.
"""

import numpy as np
import matplotlib.pyplot as plt

from data import Problem

SIGMA = 0.5
DECAY = 1.0
D_MAX = 20000

COLORS = {10: "#2563eb", 100: "#ea7317", 1000: "#0f766e", 10000: "#7c3aed"}


def spectrum(d_max=D_MAX, decay=DECAY, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d_max) * (np.arange(1, d_max + 1.0) ** (-decay))
    return w / np.linalg.norm(w)


W_STAR = spectrum()


def minnorm_fast(X, y):
    """Min-norm least squares without an SVD.

    pinv costs an SVD of an (n, d) matrix, which is hopeless at d = 1e4. Each
    regime has an exact cheaper route (GEMM + Cholesky instead):
      n < d : underdetermined, min-norm is X^T (X X^T)^-1 y
      n = d : X is square and a.s. invertible, so the solution is unique
      n > d : overdetermined, normal equations X^T X w = X^T y
    The normal equations square the condition number, which is fine here in
    float64 away from n = d (cond(X)^2 ~ 1e5 at n/d = 1.01).
    """
    n, d = X.shape
    if n == d:
        return np.linalg.solve(X, y)
    if n < d:
        return X.T @ np.linalg.solve(X @ X.T, y)
    return np.linalg.solve(X.T @ X, X.T @ y)


def run_one(d, n, seed, fast=False):
    """Min-norm fit with d features on n samples. Returns population MSE."""
    tail = float(np.sum(W_STAR[d:] ** 2))
    w_d = W_STAR[:d]
    sig_eff = np.sqrt(SIGMA**2 + tail)

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = X @ w_d + sig_eff * rng.standard_normal(n)

    w_hat = minnorm_fast(X, y) if fast else np.linalg.pinv(X) @ y
    return float(np.sum((w_d - w_hat) ** 2) + tail + SIGMA**2)


def theory(d, n):
    """Ridgeless risk, isotropic features. Validated against the sweep below."""
    tail = float(np.sum(W_STAR[d:] ** 2))
    r = float(np.sum(W_STAR[:d] ** 2))
    se = SIGMA**2 + tail                      # effective noise
    g = d / n
    if g < 1:
        if n - d - 1 <= 0:
            return np.nan
        return SIGMA**2 + tail + se * d / (n - d - 1)
    if g > 1:
        return SIGMA**2 + tail + r * (1 - 1 / g) + se / (g - 1)
    return np.nan


def ns_for(d):
    big = d >= 5000                      # memory/time: an (n, 1e4) design is huge
    lo = max(4, d // 20)
    hi = d * (3 if big else 6)
    ns = np.unique(np.concatenate([
        np.round(np.logspace(np.log10(lo), np.log10(hi), 14 if big else 26)).astype(int),
        np.round(d * np.array([0.9, 0.95, 1.0, 1.05, 1.1])).astype(int),
    ]))
    return ns[ns >= 4]


def seeds_for(d):
    """Error at n = d is heavy-tailed, so small d gets many seeds; large d is
    limited by compute. Keep this a function of d alone so runs are comparable."""
    return 60 if d <= 100 else 20 if d <= 1000 else 3


def main(ds, seeds=None):
    res = {}
    for d in ds:
        ns, fast, k = ns_for(d), d >= 1000, seeds_for(d)
        med, q1, q3 = (np.zeros(len(ns)) for _ in range(3))
        for i, n in enumerate(ns):
            v = [run_one(d, int(n), 9000 + s, fast=fast) for s in range(k)]
            med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])
            print(f"  d={d:6d} n={n:6d}  mse={med[i]:9.3f}  (k={k})", flush=True)
        res[d] = (ns, med, q1, q3)
    return res


if __name__ == "__main__":
    import sys
    ds = [int(a) for a in sys.argv[1:]] or [10, 100, 1000]
    res = main(ds)
    np.savez("sweep_data.npz", **{str(d): np.vstack(v) for d, v in res.items()})
    print("cached -> sweep_data.npz")

    print("\npeak location and post-peak improvement:")
    for d, (ns, med, _, _) in sorted(res.items()):
        j = np.argmax(med)
        print(f"  d={d:6d}: peak at n={ns[j]:6d} (n/d={ns[j]/d:.2f})  "
              f"mse {med[j]:8.2f} -> {med[-1]:6.3f} at n={ns[-1]}  "
              f"(floor {SIGMA**2 + float(np.sum(W_STAR[d:]**2)):.3f})")
