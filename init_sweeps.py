"""Does the initialization matter? Sweeps at the 100 setting, GD started off zero.

GD from w(0)=w0 only ever moves in rowspace(X), so its limit is

    w_inf = w0 + X^+ (y - X w0)          [ = X^+y + (I - X^+X) w0 ]

i.e. it keeps w0's null-space component and overwrites the row space with what
the data says. At w0 = 0 that is the min-norm solution; otherwise it is the
interpolant *closest to w0*, which is a different (larger) solution.

Consequence worth predicting before looking: null(X) is trivial whenever n >= d,
so the initialization can only matter in the OVERPARAMETERIZED regime. Expect
the curves to lie exactly on top of each other for d < n and fan out for d > n.

Two panels, mirroring the existing scripts at their middle setting:
  left  -- sweep_data.py at d = 100: fix the model, sweep n
  right -- sweep_model.py at n = 100: fix the data, sweep d

w0 is drawn as a random vector of a *fixed norm* (not fixed per-component
scale), so "init scale" is comparable across model sizes.
"""

import matplotlib.pyplot as plt
import numpy as np

from dataset import SIGMA, W_STAR, seeds_for
from sweep_data import ns_for
from sweep_model import ds_for

from figs import fig_path

INIT_SCALES = [0.0, 0.1, 1.0, 10.0]     # = ||w0||;  note ||w_star|| = 1
COLORS = {0.0: "#1c1917", 0.1: "#2563eb", 1.0: "#ea7317", 10.0: "#7c3aed"}
FIXED = 100


def run_one(d, n, seed, init_scale):
    """Min-norm-from-w0 fit with d features on n samples. Returns population MSE."""
    tail = float(np.sum(W_STAR[d:] ** 2))
    w_d = W_STAR[:d]
    sig_eff = np.sqrt(SIGMA**2 + tail)

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = X @ w_d + sig_eff * rng.standard_normal(n)

    if init_scale == 0.0:
        w0 = np.zeros(d)
    else:
        u = rng.standard_normal(d)
        w0 = init_scale * u / np.linalg.norm(u)      # ||w0|| = init_scale exactly

    # GD-from-w0 limit. Equivalent to w0 + (min-norm fit of the residual).
    w_hat = w0 + np.linalg.pinv(X) @ (y - X @ w0)
    return float(np.sum((w_d - w_hat) ** 2) + tail + SIGMA**2)


def sweep(kind):
    """kind='data': fix d=100, sweep n.   kind='model': fix n=100, sweep d."""
    xs = ns_for(FIXED) if kind == "data" else ds_for(FIXED)
    k = seeds_for(FIXED)
    out = {}
    for s in INIT_SCALES:
        med, q1, q3 = (np.zeros(len(xs)) for _ in range(3))
        for i, x in enumerate(xs):
            d, n = (FIXED, int(x)) if kind == "data" else (int(x), FIXED)
            v = [run_one(d, n, 9000 + j, s) for j in range(k)]
            med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])
        out[s] = (med, q1, q3)
        print(f"  {kind}: ||w0||={s:<5} done ({k} seeds/point)", flush=True)
    return xs, out


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    results = {}

    for ax, kind in zip(axes, ["data", "model"]):
        xs, out = sweep(kind)
        results[kind] = (xs, out)
        ratio = FIXED / xs if kind == "data" else xs / FIXED   # always d/n

        for s in INIT_SCALES:
            med, q1, q3 = out[s]
            lbl = "$w_0 = 0$ (min-norm)" if s == 0 else f"$\\|w_0\\| = {s:g}$"
            ax.plot(ratio, med, color=COLORS[s], lw=2, label=lbl)
            ax.fill_between(ratio, q1, q3, color=COLORS[s], alpha=0.12, lw=0)

        ax.axvline(1.0, color="#1c1917", ls="--", lw=1.2, alpha=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$d/n$   (params / data points)")
        ax.set_ylabel("population MSE")
        ax.axhline(SIGMA**2, color="#78716c", lw=1, ls=":", zorder=0)
        title = (f"sweep_data at $d$ = {FIXED}  (fix model, add data)" if kind == "data"
                 else f"sweep_model at $n$ = {FIXED}  (fix data, grow model)")
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.15, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Initialization only matters where there is a null space ($d > n$)",
                 fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fig_path("init_sweeps.png"), dpi=160)
    print("wrote init_sweeps.png")

    for kind, (xs, out) in results.items():
        ratio = FIXED / xs if kind == "data" else xs / FIXED
        print(f"\n{kind}: median MSE by d/n")
        print("  d/n     " + "  ".join(f"|w0|={s:<8g}" for s in INIT_SCALES))
        for i in range(len(xs)):
            if 0.2 <= ratio[i] <= 6:
                cells = "  ".join(f"{out[s][0][i]:<13.4g}" for s in INIT_SCALES)
                print(f"  {ratio[i]:<8.2f}{cells}")


if __name__ == "__main__":
    main()
