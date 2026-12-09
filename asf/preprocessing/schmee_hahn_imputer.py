from typing import Any
import numpy as np
from scipy.stats import norm


def schmee_hahn_impute(
    base_epm: Any,
    y_raw: np.ndarray,
    X_exp: np.ndarray,
    em_max_iter: int = 20,
    em_tol: float = 1e-3,
    em_min_sigma: float = 1e-6,
    budget: float = 300.0,
) -> tuple[np.ndarray, object | None]:
    """
    Perform Schmee & Hahn iterative imputation on the log scale.

    Args:
        y_raw: raw runtimes array (NaN for missing entries).
        X_exp: expanded feature matrix used for fitting.

    Returns:
        (y_imputed, model): y_imputed is array of log-scale targets (NaN where input was
        NaN).
            model is the fitted model instance trained on the final imputed targets.
    """
    mask_not_nan = ~np.isnan(y_raw)
    if not mask_not_nan.any():
        return np.full_like(y_raw, np.nan, dtype=float), None

    mask_obs = mask_not_nan & (y_raw < budget)
    mask_cens = mask_not_nan & (y_raw >= budget)

    y_imputed = np.full_like(y_raw, np.nan, dtype=float)
    if mask_obs.any():
        y_imputed[mask_obs] = y_raw[mask_obs].astype(float)
    if mask_cens.any():
        y_imputed[mask_cens] = budget

    fit_mask = mask_not_nan
    prev_vals = y_imputed.copy()

    model = base_epm()

    for _ in range(em_max_iter):
        model.fit(X_exp[fit_mask], y_imputed[fit_mask])

        mu_all = np.asarray(model.predict(X_exp)).reshape(-1)

        if mask_obs.any():
            resid = y_imputed[mask_obs] - mu_all[mask_obs]
            sigma = np.sqrt(np.mean(resid**2))
        else:
            sigma = 0.0
        sigma = max(sigma, em_min_sigma)

        if mask_cens.any():
            mu_c = mu_all[mask_cens]
            z = (budget - mu_c) / sigma
            # Inverse Mills ratio phi(z) / (1 - Phi(z)) in log space: the
            # naive 1 - norm.cdf(z) underflows to 0 for z > ~8, which would
            # impute far-tail timeouts at mu_c, i.e. below the budget.
            mills = np.exp(norm.logpdf(z) - norm.logsf(z))
            expected = mu_c + sigma * mills
            # E[Y | Y >= budget] >= budget; guard against rounding.
            y_imputed[mask_cens] = np.maximum(expected, budget)

            delta = np.max(np.abs(y_imputed[mask_cens] - prev_vals[mask_cens]))
        else:
            delta = 0.0

        prev_vals[mask_cens] = y_imputed[mask_cens]
        if delta < em_tol:
            break

    return y_imputed, model
