"""
analysis.py
-----------
Reusable module for statistical modeling and interpretation.
"""

import numpy as np
import pandas as pd
from scipy import stats


def fit_linear_model(df: pd.DataFrame, target: str, features: list) -> dict:
    """
    Fit a multiple linear regression model using least squares (via numpy).
    Returns coefficients, residuals, R², and p-values.
    """
    X = df[features].values
    y = df[target].values

    # Add intercept column
    X_b = np.column_stack([np.ones(len(X)), X])

    # Least squares solution
    coeffs, residuals_sum, rank, sv = np.linalg.lstsq(X_b, y, rcond=None)

    y_pred = X_b @ coeffs
    residuals = y - y_pred

    # R² score
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    # Standard errors and p-values (t-test for each coefficient)
    n, k = X_b.shape
    mse = ss_res / (n - k)
    var_coeff = mse * np.linalg.inv(X_b.T @ X_b).diagonal()
    std_errors = np.sqrt(var_coeff)
    t_stats = coeffs / std_errors
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))

    result = {
        "intercept": coeffs[0],
        "coefficients": dict(zip(features, coeffs[1:])),
        "std_errors": dict(zip(["intercept"] + features, std_errors)),
        "t_stats": dict(zip(["intercept"] + features, t_stats)),
        "p_values": dict(zip(["intercept"] + features, p_values)),
        "r_squared": r_squared,
        "residuals": residuals,
        "y_pred": y_pred,
        "y_actual": y,
        "n": n,
        "k": k - 1  # number of features (excluding intercept)
    }

    return result


def interpret_model(result: dict) -> str:
    """
    Print a human-readable interpretation of a fitted linear model.
    """
    lines = []
    lines.append("=" * 55)
    lines.append("  MODEL INTERPRETATION")
    lines.append("=" * 55)
    lines.append(f"  R²        : {result['r_squared']:.4f}  "
                 f"({'strong' if result['r_squared'] > 0.7 else 'moderate' if result['r_squared'] > 0.4 else 'weak'} fit)")
    lines.append(f"  Intercept : {result['intercept']:.4f}")
    lines.append("")
    lines.append("  Coefficients:")
    for feat, coef in result["coefficients"].items():
        pval = result["p_values"][feat]
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "(ns)"
        direction = "↑ positive" if coef > 0 else "↓ negative"
        lines.append(f"    {feat:20s}: {coef:8.4f}  p={pval:.4f} {sig}  [{direction}]")
    lines.append("")
    lines.append("  Significance: *** p<0.001  ** p<0.01  * p<0.05  (ns) not significant")
    lines.append("=" * 55)
    return "\n".join(lines)


def residual_diagnostics(residuals: np.ndarray) -> dict:
    """
    Run basic residual diagnostics:
    - Shapiro-Wilk normality test
    - Mean (should be ~0)
    - Std dev
    """
    stat, pval = stats.shapiro(residuals[:min(len(residuals), 5000)])
    return {
        "mean": np.mean(residuals),
        "std": np.std(residuals),
        "shapiro_stat": stat,
        "shapiro_p": pval,
        "normally_distributed": pval > 0.05
    }
