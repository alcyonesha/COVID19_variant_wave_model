"""
Integrated Disease Model for COVID-19 Variant Transitions
==========================================================
Reproduces the analysis from the manuscript using logistic curve fitting.

Usage:
    python analysis_script.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# ============ Model Functions ============

def logistic(x, a, b, c):
    """Cumulative logistic function for epidemic modeling"""
    return a / (1 + np.exp(c * (x - b)))

def diff(x, a, b, c):
    """Derivative of logistic function (daily incidence)"""
    return -((a * c * (np.exp(c * (x - b)))) / ((1 + np.exp(c * (x - b))) ** 2))

# ============ Error Metrics ============

def mape(y_true, y_pred):
    """Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def rmse(y_true, y_pred):
    """Root Mean Square Error"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))

# ============ Main Analysis ============

def run_analysis(filepath, sub='ba2', dp_var='ba5'):
    """
    Run integrated model analysis for a variant transition.
    Follows the exact logic from the original manuscript code.
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Find analysis period (original code logic)
    # z: when previous variant (sub) first appears
    # m: when new variant (dp_var) peaks
    z = df[sub][df[sub] != 0].first_valid_index()
    m = df[dp_var].idxmax()
    
    if z is None or m is None or z >= m:
        print(f"Error: Invalid data range")
        return None
    
    # Extract data
    case = df["case"][z:m]
    rate_1 = df[sub].iloc[z:m] * 0.01
    rate_2 = df[dp_var].iloc[z:m] * 0.01
    
    # Variant-specific cases
    pre = case * rate_1
    pre_cum = pre.cumsum()
    new = case * rate_2
    new_cum = new.cumsum()
    
    # Combined variant cases
    y = new + pre
    y_0 = y.cumsum()
    y_1 = pre_cum
    y_2 = new_cum
    
    # Prepare for fitting
    x_0 = np.arange(len(y_0))
    x_1 = np.arange(len(y_1))
    x_2 = np.arange(len(y_2))
    
    y_0_initial = [float(max(y_0)), len(x_0) // 2, 0.1]
    y_1_initial = [float(max(y_1)), len(x_1) // 2, 0.1]
    y_2_initial = [float(max(y_2)), len(x_2) // 2, 0.1]
    
    # Fit logistic models
    popt0, _ = curve_fit(logistic, x_0, y_0.values, maxfev=10000, method="lm", p0=y_0_initial)
    popt1, _ = curve_fit(logistic, x_1, y_1.values, maxfev=10000, method="lm", p0=y_1_initial)
    popt2, _ = curve_fit(logistic, x_2, y_2.values, maxfev=10000, method="lm", p0=y_2_initial)
    
    # Predictions (daily incidence from derivative)
    y_pred_single = diff(np.arange(len(case)), *popt0)
    y_pred_integrated = diff(np.arange(len(case)), *popt1) + diff(np.arange(len(case)), *popt2)
    
    # Ground truth: actual daily cases
    y_true = np.array(case.tolist())
    
    # Calculate metrics
    mape1 = mape(y_true, y_pred_single)
    mape2 = mape(y_true, y_pred_integrated)
    rmse1 = rmse(y_true, y_pred_single)
    rmse2 = rmse(y_true, y_pred_integrated)
    mae1 = mae(y_true, y_pred_single)
    mae2 = mae(y_true, y_pred_integrated)
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Variant Transition: {sub.upper()} → {dp_var.upper()}")
    print(f"Period: {df['date'].iloc[z]} to {df['date'].iloc[m-1]} ({len(case)} days)")
    print(f"{'='*60}")
    print(f"{'Metric':<10} {'Single':>15} {'Integrated':>15} {'Improvement':>15}")
    print(f"{'-'*60}")
    print(f"{'MAPE':<10} {mape1:>14.2f}% {mape2:>14.2f}% {mape1-mape2:>14.2f}%p")
    print(f"{'RMSE':<10} {rmse1:>15,.0f} {rmse2:>15,.0f} {rmse1-rmse2:>15,.0f}")
    print(f"{'MAE':<10} {mae1:>15,.0f} {mae2:>15,.0f} {mae1-mae2:>15,.0f}")
    
    # ===== Plotting =====
    fig, ax = plt.subplots(figsize=(10, 6))
    x_plot = np.arange(len(case))
    
    ax.bar(x_plot, y_true, alpha=0.4, color='orange', label='Actual daily cases')
    ax.plot(x_plot, y_pred_single, 'k--', linewidth=2, label='Single model')
    ax.plot(x_plot, y_pred_integrated, 'r-', linewidth=2, label='Integrated model')
    ax.set_xlabel('Days', fontsize=12)
    ax.set_ylabel('Daily Cases', fontsize=12)
    ax.set_title(f'Model Comparison: {sub.upper()} → {dp_var.upper()} Transition', fontsize=14)
    ax.legend()
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    print(f"\nFigure saved: model_comparison.png")
    plt.show()
    
    return {
        'MAPE_improvement': mape1 - mape2,
        'RMSE_improvement': rmse1 - rmse2,
        'MAE_improvement': mae1 - mae2
    }


if __name__ == "__main__":
    results = run_analysis('data_sample.csv', sub='ba2', dp_var='ba5')
