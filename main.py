"""
main.py
-------
End-to-end Data Analysis Pipeline
Demonstrates: data loading → cleaning → modeling → visualization → interpretation
"""

import os
import numpy as np
import pandas as pd

from data_loader import generate_sample_data, clean_data, summary_stats
from analysis import fit_linear_model, interpret_model, residual_diagnostics
from visualizer import plot_feature_trends, plot_actual_vs_predicted, plot_residual_diagnostics

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load & Clean ────────────────────────────────────────────────────────────
print("\n── STEP 1: Data Loading & Cleaning ──────────────────────")
df = generate_sample_data(n=300, seed=42)
df = clean_data(df)

print("\nSummary Statistics:")
print(summary_stats(df).to_string())

# ── 2. Feature Trend Plots ─────────────────────────────────────────────────────
print("\n── STEP 2: Trend Visualization ──────────────────────────")
features = ["advertising", "season_index"]
target = "sales"

plot_feature_trends(df, features, target,
                    save_path=f"{OUTPUT_DIR}/01_feature_trends.png")

# ── 3. Fit Linear Model ────────────────────────────────────────────────────────
print("\n── STEP 3: Statistical Modeling ─────────────────────────")
result = fit_linear_model(df, target=target, features=features)

# ── 4. Interpret Model ─────────────────────────────────────────────────────────
print("\n── STEP 4: Model Interpretation ─────────────────────────")
print(interpret_model(result))

# ── 5. Actual vs Predicted ─────────────────────────────────────────────────────
print("\n── STEP 5: Actual vs Predicted ──────────────────────────")
plot_actual_vs_predicted(result["y_actual"], result["y_pred"],
                         save_path=f"{OUTPUT_DIR}/02_actual_vs_predicted.png")

# ── 6. Residual Diagnostics ────────────────────────────────────────────────────
print("\n── STEP 6: Residual Diagnostics ─────────────────────────")
diag = residual_diagnostics(result["residuals"])
print(f"  Residual mean      : {diag['mean']:.4f}  (ideal: ~0)")
print(f"  Residual std       : {diag['std']:.4f}")
print(f"  Shapiro-Wilk p     : {diag['shapiro_p']:.4f}  "
      f"({'✓ Normal' if diag['normally_distributed'] else '✗ Not normal'})")

plot_residual_diagnostics(result["residuals"], result["y_pred"],
                          save_path=f"{OUTPUT_DIR}/03_residual_diagnostics.png")

print(f"\n✅ Pipeline complete. All plots saved to '{OUTPUT_DIR}/'")
