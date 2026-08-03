"""Figure: test MSE vs model size, at several dataset sizes.

The mirror of plot_sweeps.py. Left is raw d, right is rescaled by d/n, where
the curves collapse onto a single shape peaked at the interpolation threshold.
"""

import numpy as np
import matplotlib.pyplot as plt

from figs import cache_path, fig_path

SIGMA = 0.5
COLORS = {10: "#2563eb", 100: "#ea7317", 1000: "#059669", 10000: "#7c3aed"}
STYLES = {10: "-", 100: "--", 1000: "-.", 10000: (0, (3, 1, 1, 1, 1, 1))}
INK, MUTED = "#1c1917", "#78716c"


def load(path=None):
    z = np.load(path or cache_path("sweep_model.npz"))
    return {int(k): z[k] for k in z.files}


def plot(res, fname="sweep_model.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    for n in sorted(res):
        ds, med, q1, q3 = res[n]
        c, ls = COLORS[n], STYLES[n]
        for ax, x in ((ax1, ds), (ax2, ds / n)):
            ax.fill_between(x, q1, q3, color=c, alpha=0.13, lw=0)
            ax.plot(x, med, color=c, lw=2, ls=ls, label=f"$n$ = {n:,}")
        j = np.argmax(med)
        ax1.plot(ds[j], med[j], "o", color=c, ms=6.5, mec="white", mew=1.5, zorder=5)
        ax2.plot(ds[j] / n, med[j], "o", color=c, ms=6.5, mec="white", mew=1.5, zorder=5)
        ax1.text(ds[j] * 1.15, med[j] * 1.5, f"$n$={n:,}", color=c,
                 fontsize=8.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylabel("test MSE  (min-norm, no regularization)")
        ax.grid(alpha=0.15, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax1.set_xlabel("model size  $d$")
    ax1.set_title("A. Every dataset size has its own peak, at $d = n$\n"
                  "shaded band = inter-quartile range over seeds",
                  fontsize=10.5, loc="left")
    ax1.text(ax1.get_xlim()[1] * 0.95, SIGMA**2 * 1.15, "noise floor $\\sigma^2$",
             color=MUTED, fontsize=8, ha="right")
    ax1.legend(frameon=False, fontsize=9, loc="upper left")

    ax2.axvline(1.0, color=INK, ls="--", lw=1.2, alpha=0.6)
    ax2.set_xlabel("parameter-to-data ratio  $d/n$")
    ax2.set_title("B. Rescaled by $d/n$, the curves collapse\n"
                  "classical regime on the left, modern regime on the right",
                  fontsize=10.5, loc="left")
    ax2.annotate("interpolation threshold", xy=(1.0, 3), xytext=(1.7, 60),
                 fontsize=8.5, color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1))

    fig.tight_layout()
    fig.savefig(fig_path(fname), dpi=160)
    print(f"wrote {fname}")


if __name__ == "__main__":
    res = load()
    plot(res)
    print(f"\n{'n':>7} {'peak d':>8} {'d/n':>6} {'peak MSE':>10} "
          f"{'best d<n':>9} {'best d>n':>9}")
    for n in sorted(res):
        ds, med, _, _ = res[n]
        j = np.argmax(med)
        print(f"{n:7d} {int(ds[j]):8d} {ds[j]/n:6.2f} {med[j]:10.1f} "
              f"{med[ds < n].min():9.3f} {med[ds > n].min():9.3f}")
