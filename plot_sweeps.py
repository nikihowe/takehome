"""Figure: test MSE vs dataset size, at several model sizes.

Left  -- raw: each model size has its own peak, sitting exactly at n = d.
Right -- rescaled by n/d: the curves collapse, showing the peak is governed by
         the ratio, not by n or d separately.
"""

import numpy as np
import matplotlib.pyplot as plt

from figs import cache_path, fig_path

SIGMA = 0.5
# categorical hues in fixed order (validated: chroma, CVD, normal-vision floors)
COLORS = {10: "#2563eb", 100: "#ea7317", 1000: "#059669", 10000: "#7c3aed"}
STYLES = {10: "-", 100: "--", 1000: "-.", 10000: (0, (3, 1, 1, 1, 1, 1))}
INK, MUTED = "#1c1917", "#78716c"


def load(path=None):
    z = np.load(path or cache_path("sweep_data.npz"))
    return {int(k): z[k] for k in z.files}


def plot(res, fname="sweep_data.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    for d in sorted(res):
        ns, med, q1, q3 = res[d]
        c, ls = COLORS[d], STYLES[d]

        for ax, x in ((ax1, ns), (ax2, ns / d)):
            ax.fill_between(x, q1, q3, color=c, alpha=0.13, lw=0)
            ax.plot(x, med, color=c, lw=2, ls=ls, label=f"$d$ = {d:,}")

        j = np.argmax(med)
        ax1.plot(ns[j], med[j], "o", color=c, ms=6.5, mec="white", mew=1.5, zorder=5)
        ax2.plot(ns[j] / d, med[j], "o", color=c, ms=6.5, mec="white", mew=1.5, zorder=5)
        # direct label: required relief for the CVD/contrast warnings
        ax1.text(ns[j] * 1.15, med[j] * 1.5, f"$d$={d:,}", color=c,
                 fontsize=8.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.axhline(SIGMA**2, color=MUTED, lw=1, ls=":", zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylabel("test MSE  (min-norm, no regularization)")
        ax.grid(alpha=0.15, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax1.set_xlabel("dataset size  $n$")
    ax1.set_title("A. Every model size has its own peak, at $n = d$\n"
                  "shaded band = inter-quartile range over seeds",
                  fontsize=10.5, loc="left")
    ax1.text(ax1.get_xlim()[1] * 0.95, SIGMA**2 * 1.15, "noise floor $\\sigma^2$",
             color=MUTED, fontsize=8, ha="right")
    ax1.legend(frameon=False, fontsize=9, loc="upper left")

    ax2.axvline(1.0, color=INK, ls="--", lw=1.2, alpha=0.6)
    ax2.set_xlabel("data-to-parameter ratio  $n/d$")
    ax2.set_title("B. Rescaled by $n/d$, the curves collapse\n"
                  "the peak depends on the ratio, not on $n$ or $d$ alone",
                  fontsize=10.5, loc="left")
    ax2.annotate("interpolation threshold", xy=(1.0, 3), xytext=(1.6, 60),
                 fontsize=8.5, color=INK,
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1))

    fig.tight_layout()
    fig.savefig(fig_path(fname), dpi=160)
    print(f"wrote {fname}")


if __name__ == "__main__":
    res = load()
    plot(res)
    print(f"\n{'d':>7} {'peak n':>8} {'n/d':>6} {'peak MSE':>10} "
          f"{'floor':>8} {'final':>8}")
    for d in sorted(res):
        ns, med, _, _ = res[d]
        j = np.argmax(med)
        print(f"{d:7d} {int(ns[j]):8d} {ns[j]/d:6.2f} {med[j]:10.1f} "
              f"{med.min():8.3f} {med[-1]:8.3f}")
