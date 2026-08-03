"""Why growing the model plateaus but growing the data does not.

Ridgeless risk decomposes into two competing pieces:

    R = [sigma^2 + tail]  +  r(1 - 1/gamma)      +  sigma_eff^2/(gamma - 1)
        irreducible          signal dilution        noise fitting
                             (unlearnable part      (variance from fitting
                              of w*)                 noise in n samples)

Growing d at fixed n: dilution gets WORSE, noise fitting gets better. They
trade off, and the sum bottoms out at gamma = 2 -- it can never reach the floor.

Growing n at fixed d: BOTH get better. No trade-off, so the curve is monotone
once past the threshold and converges to the irreducible floor.

That asymmetry is the whole answer: data adds information, parameters do not.
"""

import numpy as np
import matplotlib.pyplot as plt

import dataset as S

from figs import fig_path

SIGMA = S.SIGMA
BLUE, ORANGE, GREEN, INK, MUTED = "#2563eb", "#ea7317", "#059669", "#1c1917", "#78716c"


def terms(d, n):
    """(irreducible, dilution, noise-fitting) for a d-parameter fit on n points."""
    tail = float(np.sum(S.W_STAR[d:] ** 2))
    r = float(np.sum(S.W_STAR[:d] ** 2))
    se = SIGMA**2 + tail
    irred = SIGMA**2 + tail
    g = d / n
    if g > 1:
        return irred, r * (1 - 1 / g), se / (g - 1)
    if n - d - 1 > 0:
        return irred, 0.0, se * d / (n - d - 1)
    return irred, 0.0, np.nan


def panel(ax, xs, tri, xlabel, title, xline, empirical=None):
    """Unstacked lines, not stacked areas: on a log axis a band's thickness does
    not correspond to its value, which makes stacked areas actively misleading."""
    irr = np.array([t[0] for t in tri])
    dil = np.array([t[1] for t in tri])
    noi = np.array([t[2] for t in tri])

    ax.plot(xs, np.maximum(dil, 1e-12), color=ORANGE, lw=2.2,
            label="signal dilution  (data can't identify it)")
    ax.plot(xs, noi, color=GREEN, lw=2.2, ls="--",
            label="noise fitting  (variance)")
    ax.plot(xs, irr, color=MUTED, lw=1.6, ls=":", label="irreducible floor")
    ax.plot(xs, irr + dil + noi, color=INK, lw=2.6, label="TOTAL test MSE")
    if empirical is not None:
        ax.plot(xs, empirical, "o", color=BLUE, ms=4, label="total (measured)")
    if np.all(dil < 1e-12):
        ax.text(xs[len(xs) // 2], 1.6e-3, "signal dilution = 0  (every direction "
                "is identifiable once $n > d$)", color=ORANGE, fontsize=9,
                ha="center", fontweight="bold")

    ax.axvline(xline, color=INK, ls="--", lw=1.1, alpha=0.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test MSE")
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.grid(alpha=0.15, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    N_FIX, D_FIX, SEEDS = 200, 200, 12

    ds = np.unique(np.round(np.logspace(np.log10(210), np.log10(20000), 34)).astype(int))
    ns = np.unique(np.round(np.logspace(np.log10(210), np.log10(20000), 34)).astype(int))

    emp_d = [np.median([S.run_one(int(d), N_FIX, 700 + s, fast=True)
                        for s in range(SEEDS)]) for d in ds]
    emp_n = [np.median([S.run_one(D_FIX, int(n), 700 + s, fast=True)
                        for s in range(SEEDS)]) for n in ns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    panel(ax1, ds, [terms(int(d), N_FIX) for d in ds], "model size  $d$",
          f"A. Grow the model ($n$ = {N_FIX} fixed)\n"
          "dilution grows as fast as noise-fitting shrinks $\\Rightarrow$ plateau",
          N_FIX, emp_d)
    panel(ax2, ns, [terms(D_FIX, int(n)) for n in ns], "dataset size  $n$",
          f"B. Grow the data ($d$ = {D_FIX} fixed)\n"
          "dilution vanishes and noise-fitting shrinks $\\Rightarrow$ monotone",
          D_FIX, emp_n)
    ax2.set_ylabel("")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.suptitle("Data adds information; parameters do not", fontsize=12,
                 x=0.005, ha="left", y=0.995)
    fig.tight_layout()
    fig.savefig(fig_path("asymmetry.png"), dpi=160)
    print("wrote asymmetry.png")

    print(f"\n{'x':>7} | grow model d (n=200)      | grow data n (d=200)")
    print(f"{'':>7} | {'dilut':>7} {'noise':>7} {'total':>7} | "
          f"{'dilut':>7} {'noise':>7} {'total':>7}")
    for v in [400, 800, 2000, 8000, 20000]:
        a = terms(v, N_FIX); b = terms(D_FIX, v)
        print(f"{v:7d} | {a[1]:7.3f} {a[2]:7.3f} {sum(a):7.3f} | "
              f"{b[1]:7.3f} {b[2]:7.3f} {sum(b):7.3f}")


if __name__ == "__main__":
    main()
