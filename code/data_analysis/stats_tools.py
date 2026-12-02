"""Small statistical helpers (no statsmodels available)."""

import numpy as np
from scipy import optimize, stats


def logistic_regression(X, y, names):
    """Maximum-likelihood logistic regression with an intercept.

    Returns a dict name -> (coef, se, z, p) and the log-likelihood.
    Standard errors from the inverse of the observed information X'WX.
    """
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)

    def nll(b):
        eta = X @ b
        return np.sum(np.logaddexp(0, eta) - y * eta)

    def grad(b):
        mu = 1 / (1 + np.exp(-(X @ b)))
        return X.T @ (mu - y)

    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad,
                            method="BFGS", options={"gtol": 1e-8,
                                                    "maxiter": 1000})
    b = res.x
    mu = 1 / (1 + np.exp(-(X @ b)))
    H = X.T @ (X * (mu * (1 - mu))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    out = {}
    for k, n in enumerate(["intercept"] + list(names)):
        z = b[k] / se[k]
        out[n] = (b[k], se[k], z, 2 * stats.norm.sf(abs(z)))
    return out, -res.fun


def weighted_trend(x, y, w):
    """Weighted least-squares slope of y on x, with its standard error and
    two-sided p-value (weights = inverse variances)."""
    x, y, w = map(lambda a: np.asarray(a, float), (x, y, w))
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)
    cov = np.linalg.inv(X.T @ W @ X)
    beta = cov @ X.T @ W @ y
    resid = y - X @ beta
    dof = len(x) - 2
    s2 = (w * resid ** 2).sum() / dof   # allow for over-dispersion
    se = np.sqrt(np.diag(cov) * max(s2, 1.0))
    t = beta[1] / se[1]
    return beta[1], se[1], 2 * stats.t.sf(abs(t), dof)


def pearson_ci(x, y, alpha=0.05):
    """Pearson r with Fisher-z confidence interval and p-value."""
    r, p = stats.pearsonr(x, y)
    n = len(x)
    z = np.arctanh(r)
    h = stats.norm.ppf(1 - alpha / 2) / np.sqrt(n - 3)
    return r, np.tanh(z - h), np.tanh(z + h), p, n


def bh_fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q
