"""Headline experiment: test/train error vs model size, at fixed dataset size.

Reproduces the classic double-descent figure. Uses the min-norm solution
(= converged GD from zero, verified in check_solvers), so the sweep is cheap.
"""

import numpy as np
import matplotlib.pyplot as plt

from dataset import Problem
from solvers import minnorm_solve

from figs import fig_path

N = 100
D_MAX = 300
SIGMA = 0.5
N_SEEDS = 50

BLUE, ORANGE, INK, MUTED = "#2563eb", "#ea7317", "#1c1917", "#78716c"


def run(decay=0.0):
    p = Problem(d_max=D_MAX, sigma=SIGMA, seed=0, decay=decay)
    ds = np.unique(np.concatenate([
        np.arange(1, 31),                    # dense at small d: the first descent
        np.arange(1, D_MAX + 1, 5),
        np.arange(max(1, N - 12), N + 13),   # dense near the threshold
    ]))

    test = np.zeros((len(ds), N_SEEDS))
    train = np.zeros((len(ds), N_SEEDS))
    for s in range(N_SEEDS):
        X, y = p.sample(N, seed=1000 + s)
        for i, d in enumerate(ds):
            Xd = X[:, :d]
            w = minnorm_solve(Xd, y)
            test[i, s] = p.population_mse(w)
            train[i, s] = np.mean((Xd @ w - y) ** 2)
    return ds, test, train


def plot(ds, test, train, decay, fname, logx=False):
    # median over seeds: near d=n the error is heavy-tailed, so the mean is
    # dominated by whichever seed drew the worst-conditioned X
    te, tr = np.median(test, axis=1), np.median(train, axis=1)
    lo, hi = np.percentile(test, [25, 75], axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = ds / N

    ax.axvspan(0.85, 1.18, color=ORANGE, alpha=0.10, lw=0)
    ax.axvline(1.0, color=INK, ls="--", lw=1.2, alpha=0.7)

    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, te, color=BLUE, lw=2, label="Test")
    ax.plot(x, np.maximum(tr, 1e-12), color=ORANGE, lw=2, ls="--", label="Train")

    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e4)
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(1 / N, D_MAX / N)
    else:
        ax.set_xlim(0, D_MAX / N)
    ax.set_xlabel("model size  $d/n$   (params / data points)")
    ax.set_ylabel("mean squared error")
    sub = (f"$w^*_j \\propto j^{{-{decay:g}}}$" if decay
           else "isotropic $w^*$ (no signal concentration)")
    ax.set_title(f"Double descent in least-squares regression\n"
                 f"n = {N} fixed, $\\sigma$ = {SIGMA}, median of {N_SEEDS} seeds — {sub}",
                 fontsize=11, loc="left")

    # direct labels (also the relief for the orange contrast warning)
    i = np.argmin(np.abs(x - (2.0 if logx else 2.4)))
    ax.text(x[i], te[i] * 2.2, "Test", color=BLUE, fontsize=11, fontweight="bold")
    ax.text(x[i], 3e-4, "Train", color=ORANGE, fontsize=11, fontweight="bold")

    if logx:   # keep clear of the legend in the top-right corner
        ax.annotate("interpolation\nthreshold  $d = n$", xy=(1.0, 3e2),
                    xytext=(0.30, 1.5e3), fontsize=9, color=INK, va="center",
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    else:
        ax.annotate("interpolation\nthreshold  $d = n$", xy=(1.0, 3e3), xytext=(1.35, 3e3),
                    fontsize=9, color=INK, va="center",
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.text(0.42, 2e-4, "classical regime", color=MUTED, fontsize=9, ha="center")
    ax.text(2.1, 2e-4, "modern regime", color=MUTED, fontsize=9, ha="center")

    # the first descent -- easy to miss on a linear axis, it lives at d/n < 0.2
    left = ds < N
    j = np.argmin(te[left])
    ax.plot(x[j], te[j], "o", color=BLUE, ms=7, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"first descent bottoms out\nat $d$ = {ds[j]}  (MSE {te[j]:.2f})",
                xy=(x[j], te[j]), xytext=(x[j], 8e-3), fontsize=8.5, color=INK,
                ha="center", arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
    ax.text(2.95, SIGMA**2 * 1.3, "noise floor $\\sigma^2$", color=MUTED,
            fontsize=8, ha="right")

    ax.grid(alpha=0.15, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_path(fname), dpi=160)
    print(f"wrote {fname}")


if __name__ == "__main__":
    for decay, fname, logx in [(0.0, "double_descent_isotropic.png", False),
                               (1.0, "double_descent.png", False),
                               (1.0, "double_descent_logx.png", True)]:
        ds, test, train = run(decay)
        plot(ds, test, train, decay, fname, logx)

        te = np.median(test, axis=1)
        left = ds < N
        print(f"  min test error in classical regime: {te[left].min():.3f} "
              f"at d={ds[left][np.argmin(te[left])]}  |  "
              f"at d=1: {te[0]:.3f}  |  peak: {te.max():.1f}")
