# Data Analysis Pipeline (Python)

A reusable, end-to-end data analysis pipeline built with NumPy, Pandas, Matplotlib, and SciPy.

## Features
- Reusable modules for data loading, cleaning, and statistical modeling
- Trend visualization with linear trend lines per feature
- Residual diagnostics (4-panel: residuals vs fitted, histogram, Q-Q plot, scale-location)
- Statistical interpretation: R², p-values, coefficient significance

## Project Structure
```
data-analysis-pipeline/
├── data_loader.py
├── analysis.py
├── visualizer.py
├── main.py
├── outputs/
│   ├── 01_feature_trends.png
│   ├── 02_actual_vs_predicted.png
│   └── 03_residual_diagnostics.png
├── requirements.txt
└── .gitignore
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py
```

## Sample Output
![Feature Trends](01_feature_trends.png)
![Actual vs Predicted](02_actual_vs_predicted.png)
![Residual Diagnostics](03_residual_diagnostics.png)

## Tech Stack
| Library | Usage |
|---------|-------|
| NumPy | Matrix operations, least squares regression |
| Pandas | Data loading, cleaning, descriptive stats |
| Matplotlib | All visualizations |
| SciPy | Statistical tests (Shapiro-Wilk, t-distribution) |
