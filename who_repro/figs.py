"""Single place that decides where figures are written."""

import os

FIGDIR = "plots"


def fig_path(name):
    """Route every savefig through plots/, creating it on demand."""
    os.makedirs(FIGDIR, exist_ok=True)
    return os.path.join(FIGDIR, os.path.basename(str(name)))
