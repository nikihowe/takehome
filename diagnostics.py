"""Why the spike happens: conditioning and coefficient blow-up.

Two claims to check against the sweep:
  1. the spike tracks 1/sigma_min(X)^2 -- the design becomes near-singular at d=n
  2. the fitted coefficients explode there, so the model is amplifying noise

Also decomposes test error into bias and variance over fresh draws of (X, y),
which localises the spike entirely in the variance term.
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
DECAY = 1.0

BLUE, ORANGE, GREEN, INK, MUTED = "#2563eb", "#ea7317", "#0f766e", "#1c1917", "#78716c"


def run():
    p = Problem(d_max=D_MAX, sigma=SIGMA, seed=0, decay=DECAY)
    ds = np.unique(np.concatenate([
        np.arange(1, D_MAX + 1, 5),
        np.arange(max(1, N - 12), N + 13),
    ]))

    smin = np.zeros((len(ds), N_SEEDS))
    wnorm = np.zeros((len(ds), N_SEEDS))
    W = np.zeros((len(ds), N_SEEDS, D_MAX))   # zero-padded estimates

    for s in range(N_SEEDS):
        X, y = p.sample(N, seed=1000 + s)
        for i, d in enumerate(ds):
            Xd = X[:, :d]
            sv = np.linalg.svd(Xd, compute_uv=False)
            smin[i, s] = sv[min(N, d) - 1] / np.sqrt(N)   # of X/sqrt(n)
            w = minnorm_solve(Xd, y)
            wnorm[i, s] = np.linalg.norm(w)
            W[i, s, :d] = w

    # bias-variance split of population MSE = ||w* - w_hat||^2 + sigma^2
    wbar = W.mean(axis=1)                                   # (len(ds), D_MAX)
    var = np.sum(W.var(axis=1, ddof=1), axis=1)

    # the plug-in ||w* - wbar||^2 is inflated by var/N_SEEDS, since wbar itself
    # fluctuates. That is enormous at d=n and would fake a bias spike, so
    # subtract it off (clipped at 0 -- the correction can overshoot when the
    # true bias is near zero and the variance is huge).
    bias2 = np.maximum(np.sum((p.w_star - wbar) ** 2, axis=1) - var / N_SEEDS, 0.0)
    return p, ds, smin, wnorm, bias2, var


def plot(p, ds, smin, wnorm, bias2, var):
    x = ds / N
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    for ax in axes:
        ax.axvline(1.0, color=INK, ls="--", lw=1.1, alpha=0.6)
        ax.grid(alpha=0.15, lw=0.6)
        ax.set_xlabel("model size  $d/n$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    ax = axes[0]
    ax.plot(x, np.median(smin, axis=1), color=GREEN, lw=2)
    ax.set_yscale("log")
    ax.set_ylabel("$\\sigma_{\\min}(X/\\sqrt{n})$")
    ax.set_title("1. the design goes near-singular", fontsize=10, loc="left")
    ax.text(1.05, np.median(smin, axis=1).min() * 3, "$d = n$", color=INK, fontsize=9)

    ax = axes[1]
    ax.plot(x, np.median(wnorm, axis=1), color=ORANGE, lw=2)
    ax.set_yscale("log")
    ax.set_ylabel("$\\|\\hat{w}\\|$")
    ax.axhline(1.0, color=MUTED, ls=":", lw=1)
    ax.text(2.9, 1.15, "$\\|w^*\\| = 1$", color=MUTED, fontsize=8, ha="right")
    ax.set_title("2. so the coefficients explode", fontsize=10, loc="left")

    ax = axes[2]
    ax.plot(x, bias2, color=BLUE, lw=2, label="bias$^2$")
    ax.plot(x, var, color=ORANGE, lw=2, ls="--", label="variance")
    ax.plot(x, bias2 + var + p.sigma**2, color=INK, lw=1.2, alpha=0.5,
            label="total test MSE")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e4)
    ax.set_ylabel("contribution to test MSE")
    ax.set_title("3. the spike is entirely variance", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle(f"Anatomy of the interpolation spike  (n = {N}, $\\sigma$ = {SIGMA}, "
                 f"{N_SEEDS} seeds)", fontsize=11, x=0.005, ha="left")
    fig.tight_layout()
    fig.savefig(fig_path("diagnostics.png"), dpi=160)
    print("wrote diagnostics.png")


if __name__ == "__main__":
    p, ds, smin, wnorm, bias2, var = run()
    plot(p, ds, smin, wnorm, bias2, var)

    sm, wn = np.median(smin, axis=1), np.median(wnorm, axis=1)
    print(f"\n{'d':>5} {'d/n':>6} {'s_min':>10} {'||w||':>9} {'bias^2':>9} {'var':>10}")
    for i, d in enumerate(ds):
        if d % 25 == 0 or abs(d - N) <= 2 or d == 1:
            print(f"{d:5d} {d/N:6.2f} {sm[i]:10.2e} {wn[i]:9.2f} "
                  f"{bias2[i]:9.3f} {var[i]:10.2f}")

    i_peak = np.argmax(var)
    print(f"\nvariance peaks at d={ds[i_peak]} (d/n={ds[i_peak]/N:.2f}), "
          f"where s_min={sm[i_peak]:.2e}")
    print(f"bias^2 is monotone decreasing over d<n: "
          f"{np.all(np.diff(bias2[ds < N]) <= 1e-9)}")
