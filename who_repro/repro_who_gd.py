"""Figure 3 of Schaeffer et al. 2303.14151, but fit with gradient descent from zero.

The paper fits with the pseudoinverse and justifies it via Appendix A: GD from
w=0 converges to the min-norm solution. That is true in the limit. This script
asks what happens at a finite step budget, which is the only thing you can
actually run.

GD from zero is a spectral filter on the min-norm solution:

    w_t = V diag(f_t(s) / s) U^T y,    f_t(s) = 1 - (1 - lr s^2 / n)^t

with lr = n / s_max^2 (the stable choice). f_t -> 1 as t -> inf, recovering
min-norm. Convergence along direction r takes ~(s_max/s_r)^2 steps, so on raw
WHO features (effective cond ~1e9 at the threshold) the trailing directions
need ~1e18 steps.

NUMERICAL NOTE: f_t must NOT be computed as 1-(1-x)**t. Here x = (s/s_max)^2,
which is ~1e-18 for the trailing modes, and in float64 1-1e-18 == 1.0 exactly,
so the naive form returns f_t = 0 for any t -- reporting those directions as
totally unlearned when they are merely slow. We use -expm1(t*log1p(-x)), which
is accurate for tiny x. solvers.gd_path_svd uses the naive form; it is fine for
well-conditioned problems but not for this one.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from who_data import load_who

from figs import fig_path

X, y = load_who()
D = X.shape[1]
NUM_REPEATS = 30
SUBSET_SIZES = np.arange(1, 50)
BUDGETS = [10**3, 10**6, 10**9, 10**12]
FOCUS = 10**6  # budget shown in the left panel


def gd_filter(s, n, t):
    """f_t(s) = 1 - (1 - lr s^2/n)^t with lr = n/s_max^2, computed stably."""
    x = (s / s[0]) ** 2          # = lr * s^2 / n, so x == 1 for the top mode
    f = np.ones_like(x)          # x == 1 -> converged in one step, f = 1
    m = x < 1
    f[m] = -np.expm1(t * np.log1p(-x[m]))
    return f


rows = []
for r in range(NUM_REPEATS):
    for n in SUBSET_SIZES:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, random_state=r, test_size=X.shape[0] - n, shuffle=True
        )
        U, S, Vt = np.linalg.svd(X_tr, full_matrices=False)
        Uty = U.T @ y_tr
        nz = S > 0

        def record(w, label):
            rows.append({
                "Num. Training Samples": n,
                "Train MSE": np.mean((X_tr @ w - y_tr) ** 2),
                "Test MSE": np.mean((X_te @ w - y_te) ** 2),
                "Solver": label,
                "Smallest Non-Zero Singular\nValue of Training Features X": S[nz].min(),
            })

        # min-norm / pseudoinverse: the t -> inf limit
        coef = np.zeros_like(S)
        coef[nz] = Uty[nz] / S[nz]
        record(Vt.T @ coef, "min-norm (pinv)")

        for t in BUDGETS:
            f = gd_filter(S, n, t)
            coef = np.zeros_like(S)
            coef[nz] = f[nz] * Uty[nz] / S[nz]
            record(Vt.T @ coef, f"GD, {t:.0e} steps")

df = pd.DataFrame(rows)
ORDER = [f"GD, {t:.0e} steps" for t in BUDGETS] + ["min-norm (pinv)"]

sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Panel 1: the paper's figure, but fit with GD -------------------------
sub = df[df["Solver"] == f"GD, {FOCUS:.0e} steps"]
by_n = sub.groupby("Num. Training Samples")
sns.lineplot(data=sub, x="Num. Training Samples", y="Train MSE", label="Train", ax=axes[0])
sns.lineplot(data=sub, x="Num. Training Samples", y="Test MSE", label="Test", ax=axes[0])
axes[0].axvline(D, color="black", ls="--", label="Interpolation Threshold")
axes[0].set_yscale("log")
# N=1 is exactly fit (single mode, f=1), giving train MSE ~1e-28 and wrecking
# the autoscale. Clip to the range the rest of the sweep occupies.
axes[0].set_ylim(bottom=0.5 * by_n["Train MSE"].mean()[2:].min(),
                 top=2 * by_n["Test MSE"].mean().max())
axes[0].set_ylabel("Mean Squared Error")
axes[0].set_title(f"Gradient Descent ({FOCUS:.0e} steps) on\n"
                  f"WHO Life Expectancy (Num Repeats: {NUM_REPEATS})")
axes[0].legend()

# --- Panel 2: test MSE across step budgets --------------------------------
sns.lineplot(data=df, x="Num. Training Samples", y="Test MSE", hue="Solver",
             hue_order=ORDER, palette="viridis_r", ax=axes[1], errorbar=None)
axes[1].axvline(D, color="black", ls="--")
axes[1].set_yscale("log")
axes[1].set_ylabel("Test Mean Squared Error")
axes[1].set_title("More GD steps -> larger spike\n(early stopping damps small-sigma modes)")
axes[1].legend(fontsize=8)

# --- Panel 3: train MSE across step budgets -------------------------------
sns.lineplot(data=df, x="Num. Training Samples", y="Train MSE", hue="Solver",
             hue_order=ORDER, palette="viridis_r", ax=axes[2], errorbar=None)
axes[2].axvline(D, color="black", ls="--")
axes[2].set_yscale("log")
axes[2].set_ylabel("Train Mean Squared Error")
axes[2].set_title("GD does not interpolate at finite budget")
axes[2].legend(fontsize=8)

fig.tight_layout()
fig.savefig(fig_path("who_fig3_gd.png"), dpi=150)

print(f"D = {D}\n")
piv = df.pivot_table(index="Num. Training Samples", columns="Solver",
                     values="Test MSE", aggfunc="mean")[ORDER]
print("mean TEST MSE near the interpolation threshold:")
print(piv.loc[14:21].to_string(float_format=lambda v: f"{v:.3g}"))
print("\nspike sharpness (test MSE at N=17 / at N=25):")
for c in ORDER:
    print(f"  {c:22s} {piv.loc[17, c] / piv.loc[25, c]:8.1f}x   (N=17: {piv.loc[17, c]:.4g})")
print("\nsaved who_fig3_gd.png")
