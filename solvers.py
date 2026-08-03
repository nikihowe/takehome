"""Least-squares solvers: gradient descent from zero, and closed forms.

Loss is L(w) = (1/2n) ||Xw - y||^2, so grad = (1/n) X^T (Xw - y).

The point of having both is that GD-from-zero is what the task asks for, but it
is slow exactly where the interesting physics is (near d = n the design is
ill-conditioned, so the small-curvature directions converge at a crawl). The
closed forms let us run big sweeps cheaply once we've checked they agree.
"""

import numpy as np


def gd_solve(X, y, n_steps=20000, lr=None, record_every=None):
    """Full-batch GD from w=0.

    lr defaults to 1/L with L the top eigenvalue of X^T X / n (stable, since
    GD on a quadratic is stable for lr < 2/L).

    If record_every is set, also returns the iterates at those step counts,
    which is how we get early stopping for free.
    """
    n, d = X.shape
    H = X.T @ X / n
    if lr is None:
        lr = 1.0 / np.linalg.eigvalsh(H)[-1]

    Xty = X.T @ y / n
    w = np.zeros(d)
    traj = {0: w.copy()} if record_every else None

    for t in range(1, n_steps + 1):
        w -= lr * (H @ w - Xty)
        if record_every and t % record_every == 0:
            traj[t] = w.copy()

    return (w, traj) if record_every else w


def minnorm_solve(X, y):
    """Minimum-norm least-squares solution -- the limit of GD from zero.

    GD from zero only ever moves in the row space of X, so among the many
    interpolating solutions when d > n it converges to the one of least norm.
    That is exactly what pinv returns.
    """
    return np.linalg.pinv(X) @ y


def spectral_solve(X, y, filt):
    """Apply a spectral filter to the least-squares solution.

    Writing X = U S V^T, the min-norm solution is w = V S^-1 U^T y. Every
    method here is that solution with the 1/s coefficients damped:

        min-norm      f(s) = 1
        ridge(lam)    f(s) = s^2/n / (s^2/n + lam)
        GD at step t  f(s) = 1 - (1 - lr s^2/n)^t

    filt is called with the singular values and returns the damping factors.
    All three shrink the small-s directions -- which is exactly where the
    interpolation spike comes from.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-10
    coef = np.zeros_like(s)
    coef[keep] = filt(s[keep]) / s[keep]
    return Vt.T @ (coef * (U.T @ y))


def gd_path_svd(X, y, steps, lr=None):
    """Exact GD-from-zero iterates, in closed form, for each t in steps.

    From w_0 = 0 the iterates are w_t = (I - (I - lr H)^t) H^+ b, which is a
    spectral filter. Avoids actually running millions of steps near d = n.
    """
    n = X.shape[0]
    s_all = np.linalg.svd(X, compute_uv=False)
    if lr is None:
        lr = 1.0 / (s_all[0] ** 2 / n)
    return {t: spectral_solve(X, y, lambda s, t=t: 1 - (1 - lr * s**2 / n) ** t)
            for t in steps}


def ridge_solve(X, y, lam):
    """argmin (1/2n)||Xw - y||^2 + (lam/2)||w||^2, via the SVD.

    Uses the n-dim or d-dim normal equations, whichever is smaller.
    """
    n, d = X.shape
    if d <= n:
        return np.linalg.solve(X.T @ X / n + lam * np.eye(d), X.T @ y / n)
    # dual form: cheaper and better conditioned when d > n
    return X.T @ np.linalg.solve(X @ X.T / n + lam * np.eye(n), y / n)
