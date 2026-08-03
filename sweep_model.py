"""Mirror of sweep_data.py: sweep model size d at several fixed dataset sizes n.

sweep_data.py answers "fix the model, add data". This answers "fix the data,
grow the model" -- the orientation of the figure in the original problem
statement. Same W_STAR and same solver, so the two are directly comparable.
"""

import numpy as np

from dataset import run_one, seeds_for, SIGMA, W_STAR, D_MAX

from figs import cache_path

COLORS = {10: "#2563eb", 100: "#ea7317", 1000: "#059669", 10000: "#7c3aed"}


def ds_for(n):
    big = n >= 5000
    lo = max(2, n // 20)
    hi = min(D_MAX, n * (2 if big else 6))
    ds = np.unique(np.concatenate([
        np.round(np.logspace(np.log10(lo), np.log10(hi), 14 if big else 26)).astype(int),
        np.round(n * np.array([0.9, 0.95, 1.0, 1.05, 1.1])).astype(int),
    ]))
    return ds[(ds >= 2) & (ds <= D_MAX)]


def main(ns):
    res = {}
    for n in ns:
        ds, k = ds_for(n), seeds_for(n)
        fast = n >= 1000 or ds.max() >= 1000
        med, q1, q3 = (np.zeros(len(ds)) for _ in range(3))
        for i, d in enumerate(ds):
            v = [run_one(int(d), int(n), 9000 + s, fast=fast) for s in range(k)]
            med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])
            print(f"  n={n:6d} d={d:6d}  mse={med[i]:9.3f}  (k={k})", flush=True)
        res[n] = (ds, med, q1, q3)
    return res


if __name__ == "__main__":
    import sys
    ns = [int(a) for a in sys.argv[1:]] or [10, 100, 1000]
    res = main(ns)
    np.savez(cache_path("sweep_model.npz"), **{str(n): np.vstack(v) for n, v in res.items()})
    print("cached -> sweep_model.npz")

    print("\npeak location and behaviour:")
    for n, (ds, med, _, _) in sorted(res.items()):
        j = np.argmax(med)
        print(f"  n={n:6d}: peak at d={int(ds[j]):6d} (d/n={ds[j]/n:.2f})  "
              f"mse {med[j]:9.1f}   best-underparam {med[ds < n].min():.3f}   "
              f"best-overparam {med[ds > n].min():.3f}")
