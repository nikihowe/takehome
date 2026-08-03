"""Reproduce Fig. 3 of Schaeffer et al. 2303.14151 on WHO Life Expectancy.

Left panel:  train/test MSE vs num training samples, spike at N = D = 17.
Right panel: smallest non-zero singular value of X_train, dipping at the same N.

Protocol copied from their linear_regression_ablations.py:
  - min-norm fit via SVD, no intercept, no standardization
  - test set is every row not sampled into train (1649 - N rows)
  - repeat r uses train_test_split(random_state=r)
  - plotted with sns.lineplot, i.e. MEAN over repeats + 95% bootstrap CI.
    Mean matters: MSE here is heavy-tailed, so the mean sits ~1000x above the
    median at small N and is far jaggier. Plotting the median gives a visibly
    different (smoother, lower) curve.
  - y-limits from their formula: bottom = 0.5 * mean train MSE at N = D+1,
    which is what hides the ~1e-20 train values below the threshold.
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

rows = []
for r in range(NUM_REPEATS):
    for n in SUBSET_SIZES:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, random_state=r, test_size=X.shape[0] - n, shuffle=True
        )
        U, S, Vt = np.linalg.svd(X_tr, full_matrices=False)
        beta = Vt.T @ ((U.T @ y_tr) / S)  # min-norm / pseudoinverse solution
        rows.append({
            "Num. Training Samples": n,
            "Train MSE": np.mean((X_tr @ beta - y_tr) ** 2),
            "Test MSE": np.mean((X_te @ beta - y_te) ** 2),
            "Smallest Non-Zero Singular\nValue of Training Features X": S[S > 0].min(),
        })
df = pd.DataFrame(rows)

# Their y-limit convention.
by_n = df.groupby("Num. Training Samples")
ymax = 2 * max(by_n["Test MSE"].mean().max(), by_n["Train MSE"].mean().max())
ymin = 0.5 * by_n["Train MSE"].mean()[D + 1]

sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

title = f"Ordinary Linear Regression on\nWHO Life Expectancy (Num Repeats: {NUM_REPEATS})"

sns.lineplot(data=df, x="Num. Training Samples", y="Train MSE", label="Train", ax=axes[0])
sns.lineplot(data=df, x="Num. Training Samples", y="Test MSE", label="Test", ax=axes[0])
axes[0].axvline(x=D, color="black", linestyle="--", label="Interpolation Threshold")
axes[0].set_ylabel("Mean Squared Error")
axes[0].set_ylim(bottom=ymin, top=ymax)
axes[0].set_yscale("log")
axes[0].set_title(title)
axes[0].legend()

sns.lineplot(
    data=df,
    x="Num. Training Samples",
    y="Smallest Non-Zero Singular\nValue of Training Features X",
    color="green",
    ax=axes[1],
)
axes[1].axvline(x=D, color="black", linestyle="--", label="Interpolation Threshold")
axes[1].set_yscale("log")
axes[1].set_title(title)
axes[1].legend()

fig.tight_layout()
fig.savefig(fig_path("who_fig3_repro.png"), dpi=150)

mean_test = by_n["Test MSE"].mean()
mean_sv = by_n["Smallest Non-Zero Singular\nValue of Training Features X"].mean()
print(f"D = {D}, N total = {X.shape[0]}")
print(f"mean test MSE  N=1: {mean_test[1]:.3g}   N=17: {mean_test[17]:.3g}   "
      f"N=49: {mean_test[49]:.3g}")
print(f"peak of mean test MSE at N = {mean_test.idxmax()}")
print(f"local peak near threshold: N = {mean_test.loc[10:25].idxmax()}")
print(f"mean min sing val  N=17: {mean_sv[17]:.3g}  (dip at N = {mean_sv.idxmin()})")
print(f"ylim = ({ymin:.3g}, {ymax:.3g})")
print("saved who_fig3_repro.png")
