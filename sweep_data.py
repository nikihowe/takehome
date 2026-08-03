"""Sweep dataset size n at several fixed model sizes d.

Does 'more data helps after the peak' hold at every d, and does the peak always
sit at n = d?

All data generation lives in dataset.py -- this file only chooses the grid and
runs the sweep.
"""

import numpy as np

from dataset import SIGMA, W_STAR, run_one, seeds_for
from figs import cache_path


def ns_for(d):
    big = d >= 5000                      # memory/time: an (n, 1e4) design is huge
    lo = max(4, d // 20)
    hi = d * (3 if big else 6)
    ns = np.unique(np.concatenate([
        np.round(np.logspace(np.log10(lo), np.log10(hi), 14 if big else 26)).astype(int),
        np.round(d * np.array([0.9, 0.95, 1.0, 1.05, 1.1])).astype(int),
    ]))
    return ns[ns >= 4]


def main(ds):
    res = {}
    for d in ds:
        ns, fast, k = ns_for(d), d >= 1000, seeds_for(d)
        med, q1, q3 = (np.zeros(len(ns)) for _ in range(3))
        for i, n in enumerate(ns):
            v = [run_one(d, int(n), 9000 + s, fast=fast) for s in range(k)]
            med[i], q1[i], q3[i] = np.median(v), *np.percentile(v, [25, 75])
            print(f"  d={d:6d} n={n:6d}  mse={med[i]:9.3f}  (k={k})", flush=True)
        res[d] = (ns, med, q1, q3)
    return res


if __name__ == "__main__":
    import sys
    ds = [int(a) for a in sys.argv[1:]] or [10, 100, 1000]
    res = main(ds)
    np.savez(cache_path("sweep_data.npz"),
             **{str(d): np.vstack(v) for d, v in res.items()})
    print("cached -> cache/sweep_data.npz")

    print("\npeak location and post-peak improvement:")
    for d, (ns, med, _, _) in sorted(res.items()):
        j = np.argmax(med)
        print(f"  d={d:6d}: peak at n={ns[j]:6d} (n/d={ns[j]/d:.2f})  "
              f"mse {med[j]:8.2f} -> {med[-1]:6.3f} at n={ns[-1]}  "
              f"(floor {SIGMA**2 + float(np.sum(W_STAR[d:]**2)):.3f})")
