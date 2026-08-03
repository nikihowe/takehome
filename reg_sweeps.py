"""Both sweeps, at a ladder of fixed regularization strengths.

Slice: d = 100 for the data sweep, n = 100 for the model sweep.

Two regularizers, evaluated as spectral filters on the same SVD:
    ridge(lam)    f(s) = s^2/n / (s^2/n + lam)
    GD at step t  f(s) = 1 - (1 - lr s^2/n)^t
lam = 0 and t -> inf both recover min-norm (no regularization).

No tuning anywhere: every curve is one fixed setting held constant across the
whole sweep.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, LinearSegmentedColormap

import dataset as S

from figs import cache_path, fig_path

SIGMA = S.SIGMA
SEEDS = 30
LAMS = np.array([0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
STEPS = np.array([3, 10, 100, 1_000, 10_000, 10**6, 10**9], dtype=float)

INK, MUTED = "#1c1917", "#78716c"


def ramp(name, lo=0.30, hi=1.0, n=256, reverse=False):
    """Single-hue sequential ramp, truncated so the lightest step stays visible
    against the surface (the raw colormaps bottom out at near-white).

    reverse=True flips the direction. Needed for early stopping: there the
    UNregularized end is large t, whereas for ridge it is small lambda. Flipping
    keeps 'light = no regularization = spike' true in every panel.
    """
    base = plt.get_cmap(name)
    stops = np.linspace(hi, lo, n) if reverse else np.linspace(lo, hi, n)
    return LinearSegmentedColormap.from_list(f"{name}_t", base(stops))


BLUES, PURPLES = ramp("Blues"), ramp("Purples", reverse=True)


def fit_all(d, n, seed):
    """One SVD, then every ridge / early-stopping solution from it."""
    tail = float(np.sum(S.W_STAR[d:] ** 2))
    w_d = S.W_STAR[:d]
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = X @ w_d + np.sqrt(SIGMA**2 + tail) * rng.standard_normal(n)

    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-10
    s, U, Vt = s[keep], U[:, keep], Vt[keep]
    uy = U.T @ y
    lr = 1.0 / (s[0] ** 2 / n)
    a = s**2 / n

    def mse(coef):
        wh = Vt.T @ (coef * uy)
        return float(np.sum((w_d - wh) ** 2) + tail + SIGMA**2)

    return ([mse((a / (a + l)) / s) for l in LAMS],
            [mse((1 - (1 - lr * a) ** t) / s) for t in STEPS])


def sweep(kind):
    """kind='data': vary n at d=100.  kind='model': vary d at n=100."""
    fixed = 100
    v = np.unique(np.concatenate([
        np.round(np.logspace(np.log10(6), np.log10(3000), 34)).astype(int),
        np.arange(fixed - 6, fixed + 7)]))
    v = v[v >= 5]

    R = np.zeros((len(v), len(LAMS)))
    E = np.zeros((len(v), len(STEPS)))
    for i, x in enumerate(v):
        d, n = (fixed, int(x)) if kind == "data" else (int(x), fixed)
        out = [fit_all(d, n, 1234 + sd) for sd in range(SEEDS)]
        R[i] = np.median([o[0] for o in out], axis=0)
        E[i] = np.median([o[1] for o in out], axis=0)
        print(f"  {kind:5s} x={x:5d}  none={R[i,0]:9.3f}  "
              f"strong={R[i,-1]:7.3f}", flush=True)
    return v, R, E


def draw(ax, xs, curves, levels, norm, cmap, xlabel, title, lo_lab, hi_lab):
    sm = ScalarMappable(norm=norm, cmap=cmap)
    for j, lv in enumerate(levels):
        c = sm.to_rgba(np.clip(lv, norm.vmin, norm.vmax))
        # draw darker lines nearer the camera. Keying on luminance rather than
        # iteration order keeps this right for both ramp directions.
        lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        ax.plot(xs, curves[:, j], color=c, lw=1.8, zorder=2 + 10 * (1 - lum))
    # direct labels on the two extremes, so identity is not colour-alone.
    # Text wears ink, not the series colour -- the light end is unreadable.
    ax.text(xs[-1] * 0.95, curves[-1, 0] * 1.28, lo_lab,
            color=INK, fontsize=8, ha="right", fontweight="bold")
    ax.text(xs[-1] * 0.95, curves[-1, -1] * 0.72, hi_lab,
            color=INK, fontsize=8, ha="right", fontweight="bold")

    ax.axvline(100, color=INK, ls="--", lw=1, alpha=0.45)
    ax.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-1, 6e1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test MSE")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.15, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return sm


def main(cached=False):
    import os
    if cached and os.path.exists(cache_path("reg_sweeps.npz")):
        z = np.load(cache_path("reg_sweeps.npz"))
        vd, Rd, Ed, vm, Rm, Em = (z[k] for k in
                                  ["vd", "Rd", "Ed", "vm", "Rm", "Em"])
        print("loaded reg_sweeps.npz")
    else:
        vd, Rd, Ed = sweep("data")
        vm, Rm, Em = sweep("model")
        np.savez(cache_path("reg_sweeps.npz"), vd=vd, Rd=Rd, Ed=Ed, vm=vm, Rm=Rm, Em=Em)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    lam_norm = LogNorm(vmin=1e-5, vmax=1.0)
    st_norm = LogNorm(vmin=3, vmax=1e9)

    s1 = draw(axes[0, 0], vm, Rm, LAMS, lam_norm, BLUES, "model size  $d$",
              "A. Ridge — grow the model ($n$ = 100)", "$\\lambda$ = 0", "$\\lambda$ = 1")
    draw(axes[0, 1], vd, Rd, LAMS, lam_norm, BLUES, "dataset size  $n$",
         "B. Ridge — grow the data ($d$ = 100)", "$\\lambda$ = 0", "$\\lambda$ = 1")
    s2 = draw(axes[1, 0], vm, Em, STEPS, st_norm, PURPLES, "model size  $d$",
              "C. Early stopping — grow the model ($n$ = 100)", "$t$ = 3", "$t$ = $10^9$")
    draw(axes[1, 1], vd, Ed, STEPS, st_norm, PURPLES, "dataset size  $n$",
         "D. Early stopping — grow the data ($d$ = 100)", "$t$ = 3", "$t$ = $10^9$")

    fig.colorbar(s1, ax=axes[0, :], pad=0.015).set_label(
        "ridge $\\lambda$   (lightest = no regularization)", fontsize=9)
    fig.colorbar(s2, ax=axes[1, :], pad=0.015).set_label(
        "GD steps $t$   (lightest = trained to convergence)", fontsize=9)
    fig.suptitle("Fixed regularization strengths across both sweeps",
                 fontsize=12, x=0.006, ha="left")
    fig.savefig(fig_path("reg_sweeps.png"), dpi=160, bbox_inches="tight")
    print("wrote reg_sweeps.png")

    i = list(vm).index(100)
    print("\ntest MSE at the interpolation threshold (x = 100):")
    for j, l in enumerate(LAMS):
        print(f"  ridge      lam={l:8.0e}: {Rm[i, j]:9.2f}")
    for j, t in enumerate(STEPS):
        print(f"  early stop   t={t:8.0e}: {Em[i, j]:9.2f}")

    print("\nfar from the threshold, large n (data sweep, n = 3000):")
    for j, l in enumerate(LAMS):
        print(f"  ridge      lam={l:8.0e}: {Rd[-1, j]:9.3f}")


if __name__ == "__main__":
    import sys
    main(cached="--cached" in sys.argv)
