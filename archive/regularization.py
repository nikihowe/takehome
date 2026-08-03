"""Deliverable 4: kill the spike, and make more data always help.

Two regularizers, which turn out to be the same idea:
  - ridge:         f(s) = s^2/n / (s^2/n + lam)
  - early stopping: f(s) = 1 - (1 - lr s^2/n)^t
Both damp the small-singular-value directions that produce the spike.

Experiment A: sweep model size d at fixed n. Does the peak survive?
Experiment B: sweep dataset size n at fixed d. Is test error monotone in n?
              (This is the actual guarantee asked for -- more data must help.)
"""

import numpy as np
import matplotlib.pyplot as plt

from dataset import Problem
from solvers import minnorm_solve

from figs import fig_path

N = 100
D_MAX = 300
SIGMA = 0.5
DECAY = 1.0
SEEDS = 30

LAMS = np.logspace(-6, 1.5, 40)
STEPS = np.unique(np.round(np.logspace(0, 7, 30)).astype(np.int64))

BLUE, ORANGE, GREEN, PURPLE = "#2563eb", "#ea7317", "#0f766e", "#7c3aed"
INK, MUTED = "#1c1917", "#78716c"


def fits(X, y, lams, steps):
    """One SVD per design, then every ridge / early-stopping solution from it."""
    n = X.shape[0]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-10
    s, U, Vt = s[keep], U[:, keep], Vt[keep]
    uy = U.T @ y
    lr = 1.0 / (s[0] ** 2 / n)

    out_l = [Vt.T @ (((s**2 / n) / (s**2 / n + l)) / s * uy) for l in lams]
    out_t = [Vt.T @ ((1 - (1 - lr * s**2 / n) ** t) / s * uy) for t in steps]
    return out_l, out_t


def experiment_a():
    """Test MSE vs model size, for min-norm / fixed ridge / tuned ridge / early stop."""
    p = Problem(d_max=D_MAX, sigma=SIGMA, seed=0, decay=DECAY)
    ds = np.unique(np.concatenate([
        np.arange(1, 31), np.arange(1, D_MAX + 1, 5),
        np.arange(N - 12, N + 13)]))

    mn = np.zeros((len(ds), SEEDS))
    ridge = np.zeros((len(ds), SEEDS, len(LAMS)))
    early = np.zeros((len(ds), SEEDS, len(STEPS)))

    for si in range(SEEDS):
        X, y = p.sample(N, seed=1000 + si)
        for i, d in enumerate(ds):
            Xd = X[:, :d]
            mn[i, si] = p.population_mse(minnorm_solve(Xd, y))
            wl, wt = fits(Xd, y, LAMS, STEPS)
            ridge[i, si] = [p.population_mse(w) for w in wl]
            early[i, si] = [p.population_mse(w) for w in wt]
    return p, ds, mn, ridge, early


def kfold_lambda(X, y, lams, k=5, seed=0):
    """Pick lam by k-fold CV -- the practical, no-oracle version."""
    n = X.shape[0]
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    err = np.zeros(len(lams))
    for f in folds:
        tr = np.setdiff1d(idx, f)
        wl, _ = fits(X[tr], y[tr], lams, [])
        for j, w in enumerate(wl):
            err[j] += np.sum((X[f] @ w - y[f]) ** 2)
    return lams[np.argmin(err)]


def experiment_b():
    """Test MSE vs dataset size at fixed d. Min-norm is non-monotone; is ridge?"""
    d = 100
    p = Problem(d_max=D_MAX, sigma=SIGMA, seed=0, decay=DECAY)
    ns = np.unique(np.concatenate([
        np.round(np.logspace(np.log10(10), np.log10(1200), 40)).astype(int),
        np.arange(d - 8, d + 9)]))

    mn = np.zeros((len(ns), SEEDS))
    r_or = np.zeros((len(ns), SEEDS))
    r_cv = np.zeros((len(ns), SEEDS))

    for si in range(SEEDS):
        for i, n in enumerate(ns):
            X, y = p.sample(int(n), seed=5000 + si)
            X = X[:, :d]
            mn[i, si] = p.population_mse(minnorm_solve(X, y))
            wl, _ = fits(X, y, LAMS, [])
            errs = [p.population_mse(w) for w in wl]
            r_or[i, si] = min(errs)                      # oracle lambda
            lam = kfold_lambda(X, y, LAMS, seed=si)      # CV lambda
            wl2, _ = fits(X, y, [lam], [])
            r_cv[i, si] = p.population_mse(wl2[0])
    return ns, d, mn, r_or, r_cv


def plot(p, ds, mn, ridge, early, ns, d_fix, b_mn, b_or, b_cv):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))

    # ---- A: vs model size
    x = ds / N
    med = lambda a: np.median(a, axis=1)
    ax1.plot(x, med(mn), color=BLUE, lw=2, label="min-norm (no reg.)")
    for lam, c, ls in [(1e-4, MUTED, ":"), (1e-2, GREEN, "-.")]:
        j = np.argmin(np.abs(LAMS - lam))
        ax1.plot(x, med(ridge[:, :, j]), color=c, lw=1.6, ls=ls,
                 label=f"ridge, fixed $\\lambda$={LAMS[j]:.0e}")
    ax1.plot(x, med(ridge.min(axis=2)), color=ORANGE, lw=2.4,
             label="ridge, tuned $\\lambda$")
    ax1.plot(x, med(early.min(axis=2)), color=PURPLE, lw=2, ls="--",
             label="early stopping, tuned $t$")

    ax1.axvline(1.0, color=INK, ls="--", lw=1.1, alpha=0.5)
    ax1.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
    ax1.text(2.9, SIGMA**2 * 1.12, "noise floor $\\sigma^2$", color=MUTED,
             fontsize=8, ha="right")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(1 / N, D_MAX / N); ax1.set_ylim(1e-1, 3e2)
    ax1.set_xlabel("model size  $d/n$")
    ax1.set_ylabel("test MSE")
    ax1.set_title("A. Regularization removes the peak\n"
                  f"n = {N} fixed", fontsize=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # ---- B: vs dataset size
    ax2.plot(ns, np.median(b_mn, axis=1), color=BLUE, lw=2, label="min-norm (no reg.)")
    ax2.plot(ns, np.median(b_or, axis=1), color=ORANGE, lw=2.4, label="ridge, tuned $\\lambda$")
    ax2.plot(ns, np.median(b_cv, axis=1), color=PURPLE, lw=2, ls="--",
             label="ridge, 5-fold CV $\\lambda$")
    ax2.axvline(d_fix, color=INK, ls="--", lw=1.1, alpha=0.5)
    ax2.text(d_fix * 1.08, 40, f"$n = d = {d_fix}$", color=INK, fontsize=9)
    ax2.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("dataset size  $n$")
    ax2.set_ylabel("test MSE")
    ax2.set_title("B. ...and makes more data always help\n"
                  f"d = {d_fix} fixed", fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")

    for ax in (ax1, ax2):
        ax.grid(alpha=0.15, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path("regularization.png"), dpi=160)
    print("wrote regularization.png")


def monotone_report(name, ns, curve):
    med = np.median(curve, axis=1)
    bad = [(int(ns[i]), int(ns[i + 1]), med[i], med[i + 1])
           for i in range(len(ns) - 1) if med[i + 1] > med[i] * 1.02]
    print(f"  {name:24s} violations of 'more data helps': {len(bad):3d}"
          f"   worst ratio {max([b[3]/b[2] for b in bad], default=1.0):8.2f}")
    return bad


if __name__ == "__main__":
    p, ds, mn, ridge, early = experiment_a()
    ns, d_fix, b_mn, b_or, b_cv = experiment_b()
    plot(p, ds, mn, ridge, early, ns, d_fix, b_mn, b_or, b_cv)

    print("\nA. peak height at d = n (median over seeds):")
    i = np.argmin(np.abs(ds - N))
    print(f"  min-norm                {np.median(mn[i]):10.2f}")
    print(f"  ridge, tuned lambda     {np.median(ridge[i].min(axis=1)):10.2f}")
    print(f"  early stopping, tuned t {np.median(early[i].min(axis=1)):10.2f}")
    print(f"  best over all d: min-norm {np.median(mn, axis=1).min():.3f}   "
          f"ridge {np.median(ridge.min(axis=2), axis=1).min():.3f}   "
          f"early-stop {np.median(early.min(axis=2), axis=1).min():.3f}")

    print("\nB. monotonicity in n (d = 100 fixed):")
    monotone_report("min-norm", ns, b_mn)
    monotone_report("ridge, tuned lambda", ns, b_or)
    monotone_report("ridge, 5-fold CV", ns, b_cv)
