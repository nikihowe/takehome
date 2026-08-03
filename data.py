"""Synthetic setup for double descent in least-squares linear regression.

Ground truth lives in a fixed d_max-dimensional feature bank:

    x ~ N(0, I_dmax),   y = x . w_star + eps,   eps ~ N(0, sigma^2)

A model of size d sees only the first d features. So d controls two things at
once, which is what makes the classical regime show up:
  - d < d_max: the model is misspecified, unseen features act as extra noise
    (bias falls as d grows)
  - d near n:  the design matrix is near-square and ill-conditioned (variance
    blows up)

w_star is scaled so the signal has unit variance, E[(x.w_star)^2] = 1,
independent of d_max. So sigma is directly the noise-to-signal ratio.
"""

import numpy as np


class Problem:
    """A fixed ground-truth regression problem. Draw train/test sets from it."""

    def __init__(self, d_max=200, sigma=0.5, seed=0, decay=0.0):
        """decay: power-law falloff of the true coefficients, w*_j ~ j^-decay.

        decay=0 spreads the signal evenly over all d_max features, so growing d
        buys almost no bias reduction and there is no classical descent -- the
        curve is a bare ramp into the spike. decay>0 concentrates the signal in
        the early features, which is what produces the textbook U on the left.
        """
        self.d_max = d_max
        self.sigma = sigma
        self.decay = decay
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(d_max)
        if decay:
            w *= (np.arange(1, d_max + 1)) ** (-decay)
        self.w_star = w / np.linalg.norm(w)  # => E[(x.w*)^2] = 1

    def sample(self, n, seed):
        """n draws. Returns full-width X (n, d_max) and noisy y (n,)."""
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, self.d_max))
        y = X @ self.w_star + self.sigma * rng.standard_normal(n)
        return X, y

    def population_mse(self, w_hat):
        """Exact test MSE against fresh data, no Monte Carlo needed.

        Since x ~ N(0, I): E[(x.w* + eps - x.w_hat)^2] = ||w* - w_hat||^2 + sigma^2.
        w_hat is zero-padded to d_max if the model used fewer features.
        """
        w = np.zeros(self.d_max)
        w[: len(w_hat)] = w_hat
        return float(np.sum((self.w_star - w) ** 2) + self.sigma**2)
