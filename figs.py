"""Single place that decides where outputs are written.

  plots/   rendered figures
  cache/   computed sweep results (.npz), so replotting never re-runs a sweep
"""

import os

FIGDIR = "plots"
CACHEDIR = "cache"


def fig_path(name):
    """Route every savefig through plots/, creating it on demand."""
    os.makedirs(FIGDIR, exist_ok=True)
    return os.path.join(FIGDIR, os.path.basename(str(name)))


def cache_path(name):
    """Route every sweep result through cache/, creating it on demand."""
    os.makedirs(CACHEDIR, exist_ok=True)
    return os.path.join(CACHEDIR, os.path.basename(str(name)))
