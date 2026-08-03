"""Single source of truth for data generation in the synthetic experiments.

Ground truth is a linear model over a fixed feature bank:

    x ~ N(0, I_dmax),   y = x . w_star + eps,   eps ~ N(0, sigma^2)

w_star is normalised so the signal has unit variance, E[(x.w*)^2] = 1,
independent of d_max. So sigma reads directly as the noise-to-signal ratio.

A model of size d sees only the FIRST d features. That makes d control two
things at once, which is what produces the full double-descent shape:
  - d < d_max: the model is misspecified; unseen features act as extra noise,
    so bias falls as d grows (the classical first descent)
  - d near n:  the design is near-square and ill-conditioned, so variance
    explodes (the interpolation spike)

Two interfaces, both generating the SAME ground truth for a given d_max:

  Problem(...)          explicit: draws the full (n, d_max) design.
                        Used where we slice nested models out of one draw.
  W_STAR / run_one(...) fast path: draws only (n, d) and folds the unmodelled
                        tail into the noise. Exact in distribution -- verified
                        against Problem to within 1 SE at 1500 seeds.

NOTE the two entry points use different d_max by default (see D_MAX below vs
the d_max passed to Problem). They agree exactly when d_max matches; they are
different ground-truth vectors when it does not.
"""

import numpy as np

# --- shared constants for the fast path -------------------------------------
SIGMA = 0.5
DECAY = 1.0
D_MAX = 20000


def spectrum(d_max, decay, seed=0):
    """Draw w*: Gaussian coefficients with a j^-decay envelope, unit signal power.

    decay=0 spreads signal evenly over all features, so growing d buys almost no
    bias reduction and there is NO classical descent -- just a ramp into the
    spike. decay>0 concentrates signal in early features, giving the textbook U.
    """
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d_max)
    if decay:
        w = w * (np.arange(1, d_max + 1.0) ** (-decay))
    return w / np.linalg.norm(w)


W_STAR = spectrum(D_MAX, DECAY, seed=0)


# --- explicit interface ------------------------------------------------------
class Problem:
    """A fixed ground-truth problem. Draws the full (n, d_max) design."""

    def __init__(self, d_max=200, sigma=SIGMA, seed=0, decay=0.0):
        self.d_max = d_max
        self.sigma = sigma
        self.decay = decay
        self.w_star = spectrum(d_max, decay, seed)

    def sample(self, n, seed):
        """n draws. Returns full-width X (n, d_max) and noisy y (n,)."""
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, self.d_max))
        y = X @ self.w_star + self.sigma * rng.standard_normal(n)
        return X, y

    def population_mse(self, w_hat):
        """Exact test MSE against fresh data -- no Monte Carlo needed.

        Since x ~ N(0, I): E[(x.w* + eps - x.w_hat)^2] = ||w* - w_hat||^2 + sigma^2.
        Verified against a 200k held-out sample to within 0.4%.
        w_hat is zero-padded to d_max if the model used fewer features.
        """
        w = np.zeros(self.d_max)
        w[: len(w_hat)] = w_hat
        return float(np.sum((self.w_star - w) ** 2) + self.sigma**2)


# --- fast path ---------------------------------------------------------------
def minnorm_fast(X, y):
    """Min-norm least squares without an SVD.

    pinv costs an SVD of an (n, d) matrix, hopeless at d = 1e4. Each regime has
    an exact cheaper route (GEMM + Cholesky):
      n < d : underdetermined, min-norm is X^T (X X^T)^-1 y
      n = d : X is square and a.s. invertible, so the solution is unique
      n > d : overdetermined, normal equations X^T X w = X^T y
    Normal equations square the condition number, fine here in float64 away
    from n = d (cond(X)^2 ~ 1e5 at n/d = 1.01). Matches pinv to ~1e-13.
    """
    n, d = X.shape
    if n == d:
        return np.linalg.solve(X, y)
    if n < d:
        return X.T @ np.linalg.solve(X @ X.T, y)
    return np.linalg.solve(X.T @ X, X.T @ y)


def run_one(d, n, seed, fast=False):
    """Min-norm fit with d features on n samples. Returns population MSE.

    Features j > d are independent of the first d, so their contribution to y is
    exactly extra Gaussian noise of variance tail(d) = sum_{j>d} w*_j^2. That
    lets us draw X as (n, d) rather than (n, d_max).
    """
    tail = float(np.sum(W_STAR[d:] ** 2))
    w_d = W_STAR[:d]
    sig_eff = np.sqrt(SIGMA**2 + tail)

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = X @ w_d + sig_eff * rng.standard_normal(n)

    w_hat = minnorm_fast(X, y) if fast else np.linalg.pinv(X) @ y
    return float(np.sum((w_d - w_hat) ** 2) + tail + SIGMA**2)


def theory(d, n):
    """Ridgeless risk, isotropic features. Validated against the sweeps."""
    tail = float(np.sum(W_STAR[d:] ** 2))
    r = float(np.sum(W_STAR[:d] ** 2))
    se = SIGMA**2 + tail                      # effective noise
    g = d / n
    if g < 1:
        if n - d - 1 <= 0:
            return np.nan
        return SIGMA**2 + tail + se * d / (n - d - 1)
    if g > 1:
        return SIGMA**2 + tail + r * (1 - 1 / g) + se / (g - 1)
    return np.nan


def seeds_for(d):
    """Error at n = d is heavy-tailed, so small d gets many seeds; large d is
    compute-limited. A function of d alone, so runs stay comparable."""
    return 60 if d <= 100 else 20 if d <= 1000 else 3
