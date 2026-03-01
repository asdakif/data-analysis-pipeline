"""
visualizer.py
-------------
Reusable module for trend and residual visualizations using Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats


PALETTE = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "accent": "#F18F01",
    "light": "#F5F5F5",
    "dark": "#2D2D2D",
    "residual_pos": "#2E86AB",
    "residual_neg": "#E84855",
}


def _style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10, color=PALETTE["dark"])
    ax.set_xlabel(xlabel, fontsize=11, color=PALETTE["dark"])
    ax.set_ylabel(ylabel, fontsize=11, color=PALETTE["dark"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=PALETTE["dark"])
    ax.set_facecolor(PALETTE["light"])


def plot_feature_trends(df, features, target, save_path=None):
    """
    Scatter plots of each feature vs target with a linear trend line.
    """
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor("white")
    fig.suptitle("Feature vs Target — Trend Analysis", fontsize=15,
                 fontweight="bold", color=PALETTE["dark"], y=1.02)

    for ax, feat in zip(axes, features):
        x = df[feat].values
        y = df[target].values

        # Scatter
        ax.scatter(x, y, alpha=0.45, s=30, color=PALETTE["primary"], edgecolors="none")

        # Trend line
        m, b, r, p, _ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 200)
        ax.plot(x_line, m * x_line + b, color=PALETTE["accent"], linewidth=2.5,
                label=f"r={r:.2f}, p={p:.3f}")

        _style_ax(ax, f"{feat} → {target}", feat, target)
        ax.legend(fontsize=9, framealpha=0.7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualizer] Saved trend plot → {save_path}")
    return fig


def plot_actual_vs_predicted(y_actual, y_pred, save_path=None):
    """
    Actual vs Predicted scatter plot with perfect-fit line.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor("white")

    ax.scatter(y_actual, y_pred, alpha=0.5, s=30, color=PALETTE["primary"], edgecolors="none")

    lims = [min(y_actual.min(), y_pred.min()) - 5,
            max(y_actual.max(), y_pred.max()) + 5]
    ax.plot(lims, lims, "--", color=PALETTE["accent"], linewidth=2, label="Perfect fit")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    _style_ax(ax, "Actual vs Predicted", "Actual", "Predicted")
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualizer] Saved actual vs predicted → {save_path}")
    return fig


def plot_residual_diagnostics(residuals, y_pred, save_path=None):
    """
    2x2 residual diagnostic panel:
    1. Residuals vs Fitted
    2. Histogram of residuals
    3. Q-Q plot
    4. Scale-Location plot
    """
    fig = plt.figure(figsize=(13, 10))
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

    fig.suptitle("Residual Diagnostics", fontsize=16,
                 fontweight="bold", color=PALETTE["dark"])

    # --- 1. Residuals vs Fitted ---
    ax1 = fig.add_subplot(gs[0, 0])
    colors = [PALETTE["residual_pos"] if r >= 0 else PALETTE["residual_neg"] for r in residuals]
    ax1.scatter(y_pred, residuals, c=colors, alpha=0.5, s=25, edgecolors="none")
    ax1.axhline(0, color=PALETTE["accent"], linewidth=1.8, linestyle="--")
    _style_ax(ax1, "Residuals vs Fitted", "Fitted Values", "Residuals")

    # --- 2. Histogram of residuals ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(residuals, bins=30, color=PALETTE["primary"], alpha=0.75, edgecolor="white")
    mu, sigma = residuals.mean(), residuals.std()
    x_norm = np.linspace(residuals.min(), residuals.max(), 200)
    pdf = stats.norm.pdf(x_norm, mu, sigma)
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x_norm, pdf, color=PALETTE["accent"], linewidth=2.5)
    ax2_twin.set_yticks([])
    ax2_twin.spines["top"].set_visible(False)
    _style_ax(ax2, "Residual Distribution", "Residual", "Frequency")

    # --- 3. Q-Q Plot ---
    ax3 = fig.add_subplot(gs[1, 0])
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax3.scatter(osm, osr, color=PALETTE["primary"], alpha=0.5, s=25, edgecolors="none")
    line_x = np.array([osm.min(), osm.max()])
    ax3.plot(line_x, slope * line_x + intercept, color=PALETTE["accent"], linewidth=2)
    _style_ax(ax3, "Q-Q Plot (Normality Check)", "Theoretical Quantiles", "Sample Quantiles")

    # --- 4. Scale-Location ---
    ax4 = fig.add_subplot(gs[1, 1])
    sqrt_abs_res = np.sqrt(np.abs(residuals))
    ax4.scatter(y_pred, sqrt_abs_res, color=PALETTE["secondary"],
                alpha=0.5, s=25, edgecolors="none")
    # Smoothed trend via sorted
    sorted_idx = np.argsort(y_pred)
    window = max(1, len(y_pred) // 20)
    smoothed = np.convolve(sqrt_abs_res[sorted_idx],
                           np.ones(window) / window, mode="valid")
    x_smooth = y_pred[sorted_idx][window // 2: window // 2 + len(smoothed)]
    ax4.plot(x_smooth, smoothed, color=PALETTE["accent"], linewidth=2)
    _style_ax(ax4, "Scale-Location", "Fitted Values", "√|Residuals|")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualizer] Saved residual diagnostics → {save_path}")
    return fig
