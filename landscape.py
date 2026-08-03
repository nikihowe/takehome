"""The (n, d) error landscape: where does double descent live?

Sweeps model size and dataset size jointly and draws test MSE as a heatmap.
The whole phenomenon is one ridge along n = d -- both the parameter-wise and
sample-wise double descent curves are just slices through it.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from dataset import run_one, SIGMA

from figs import cache_path, fig_path

MUTED = "#78716c"

SEEDS = 5
GRID = 42
D_LO, D_HI = 4, 1500
N_LO, N_HI = 4, 4000


def run():
    ds = np.unique(np.round(np.logspace(np.log10(D_LO), np.log10(D_HI), GRID)).astype(int))
    ns = np.unique(np.round(np.logspace(np.log10(N_LO), np.log10(N_HI), GRID)).astype(int))
    Z = np.zeros((len(ds), len(ns)))
    for i, d in enumerate(ds):
        for j, n in enumerate(ns):
            Z[i, j] = np.median([run_one(int(d), int(n), 200 + s, fast=True)
                                 for s in range(SEEDS)])
        print(f"  d={d:5d} done", flush=True)
    return ds, ns, Z


def plot(ds, ns, Z, fname="landscape.png", flip=False):
    """flip=False: x = n, y = d.   flip=True: x = d, y = n (the transpose).

    Same surface either way -- only which axis you read as 'the thing you
    control' changes. Worth having both: the d-on-x version lines up with the
    classic parameter-count figure, the n-on-x version with the data-scaling one.
    """
    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    xs, ys, C = (ds, ns, Z.T) if flip else (ns, ds, Z)
    # sequential single-hue ramp; log norm because the ridge spans 4 decades
    im = ax.pcolormesh(xs, ys, C, cmap="Blues", shading="nearest",
                       norm=LogNorm(vmin=max(SIGMA**2, Z.min()), vmax=Z.max()))
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("test MSE  (min-norm, no regularization)", fontsize=9)

    lim = [max(N_LO, D_LO), min(N_HI, D_HI)]
    ax.plot(lim, lim, color="#1c1917", lw=1.6, ls="--", alpha=0.85)
    ax.text(30, 21, "$n = d$", color="#1c1917", fontsize=11,
            rotation=45, rotation_mode="anchor",
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))

    # draw the two slices literally, rather than describing them
    d_sl, n_sl = 300, 60
    sample_wise = dict(color="#7c3aed", lw=1.4, alpha=0.9)   # fix d, add data
    param_wise = dict(color="#059669", lw=1.4, alpha=0.9)    # fix n, grow model
    if flip:
        ax.axvline(d_sl, **sample_wise)
        ax.axhline(n_sl, **param_wise)
    else:
        ax.axhline(d_sl, **sample_wise)
        ax.axvline(n_sl, **param_wise)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("model size  $d$" if flip else "dataset size  $n$")
    ax.set_ylabel("dataset size  $n$" if flip else "model size  $d$")
    ax.set_title("The double-descent ridge lives along $n = d$\n"
                 "every curve we plotted is a slice through this surface",
                 fontsize=11, loc="left")

    if flip:
        ax.text(d_sl * 1.15, 3600, "fix $d$, add data\n(sample-wise)",
                color="#7c3aed", fontsize=8.5, va="top", fontweight="bold")
        ax.text(1150, n_sl * 1.15, "fix $n$, grow model\n(parameter-wise)",
                color="#059669", fontsize=8.5, ha="right", fontweight="bold")
        ax.text(6, 1500, "more data than parameters\n"
                "$\\rightarrow$ error is low and well-behaved",
                fontsize=8.5, color=MUTED, ha="left")
    else:
        ax.text(3600, d_sl * 1.18, "fix $d$, add data\n(sample-wise)",
                color="#7c3aed", fontsize=8.5, ha="right", fontweight="bold")
        ax.text(n_sl * 1.15, 1150, "fix $n$, grow model\n(parameter-wise)",
                color="#059669", fontsize=8.5, fontweight="bold")
        ax.text(1500, 6, "more data than parameters\n"
                "$\\rightarrow$ error is low and well-behaved",
                fontsize=8.5, color=MUTED, ha="center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path(fname), dpi=160)
    print(f"wrote {fname}")


if __name__ == "__main__":
    import os
    import sys
    if "--cached" in sys.argv and os.path.exists(cache_path("landscape.npz")):
        z = np.load(cache_path("landscape.npz"))
        ds, ns, Z = z["ds"], z["ns"], z["Z"]
        print("loaded landscape.npz")
    else:
        ds, ns, Z = run()
        np.savez(cache_path("landscape.npz"), ds=ds, ns=ns, Z=Z)
    plot(ds, ns, Z)
    plot(ds, ns, Z, fname="landscape_flipped.png", flip=True)
    i, j = np.unravel_index(np.argmax(Z), Z.shape)
    print(f"worst cell: d={ds[i]}, n={ns[j]} (n/d={ns[j]/ds[i]:.2f}), MSE={Z[i,j]:.1f}")
