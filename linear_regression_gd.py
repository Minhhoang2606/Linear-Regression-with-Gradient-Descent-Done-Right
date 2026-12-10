"""
Linear Regression with Gradient Descent, Done Right
===================================================
End-to-end Python 3 companion script for the refreshed tutorial article.

- Parameters: Reads "data.csv" from the repository root (plus scikit-learn's Diabetes dataset).
- Purpose: Reproduces every numeric result in Sections 2-9 (train/test split, OLS ground-truth
  benchmark, finite-difference gradient check, unscaled GD convergence trap, standardized GD
  with stopping criteria and divergence guard, held-out test metrics, and multivariate GD
  benchmarked against scikit-learn) and regenerates all 6 diagnostic figures in "figures/".
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_mse(b, m, x, y):
    """
    Compute Mean Squared Error (MSE) for a 1D linear model y_hat = m * x + b.
    - Parameters: b (intercept), m (slope), x and y (1D NumPy arrays).
    - Purpose: Vectorized cost evaluation replacing row-by-row Python loops.
    """
    preds = m * x + b
    return float(np.mean((y - preds) ** 2))


def compute_gradients(b, m, x, y):
    """
    Compute analytical partial derivatives of MSE with respect to b and m.
    - Parameters: b (intercept), m (slope), x and y (1D NumPy arrays).
    - Purpose: Provide exact gradient updates for 1D linear regression.
    """
    residuals = y - (m * x + b)
    grad_b = float(-2.0 * np.mean(residuals))
    grad_m = float(-2.0 * np.mean(x * residuals))
    return grad_b, grad_m


def gradient_descent_unscaled(x, y, lr=0.0001, num_iterations=1000, track=False):
    """
    Run naive unscaled batch gradient descent starting from (b=0, m=0).
    - Parameters: x, y (1D NumPy arrays), lr (step size), num_iterations (fixed loop count),
      track (whether to return full parameter and loss trajectories for plotting).
    - Purpose: Reproduce the classic tutorial's unscaled convergence behavior.
    """
    b, m = 0.0, 0.0
    b_hist, m_hist, loss_hist = [b], [m], [compute_mse(b, m, x, y)]
    for _ in range(num_iterations):
        grad_b, grad_m = compute_gradients(b, m, x, y)
        b -= lr * grad_b
        m -= lr * grad_m
        if track:
            b_hist.append(b)
            m_hist.append(m)
            loss_hist.append(compute_mse(b, m, x, y))
    if track:
        return b, m, np.array(b_hist), np.array(m_hist), np.array(loss_hist)
    return b, m


def fit_linear_gd(x, y, lr=0.1, max_iters=1000, tol=1e-7, track=False):
    """
    Fit 1D linear regression via gradient descent with feature standardization,
    gradient-norm early stopping, and an overflow divergence guard.
    - Parameters: x, y (1D NumPy arrays), lr (learning rate), max_iters (step cap),
      tol (gradient norm threshold), track (whether to return standardized trajectories).
    - Purpose: Achieve fast, exact convergence and map parameters back to original x units.
    """
    mu_x, sigma_x = x.mean(), x.std()
    xs = (x - mu_x) / sigma_x
    b_s, m_s = 0.0, 0.0
    bs_hist, ms_hist, loss_hist = [], [], []

    for step in range(1, max_iters + 1):
        residuals = y - (m_s * xs + b_s)
        loss = float(np.mean(residuals ** 2))
        if not np.isfinite(loss):
            raise ValueError(f"Gradient descent diverged at iteration {step} (lr={lr}).")
        bs_hist.append(b_s)
        ms_hist.append(m_s)
        loss_hist.append(loss)

        grad_b = float(-2.0 * np.mean(residuals))
        grad_m = float(-2.0 * np.mean(xs * residuals))
        if np.hypot(grad_b, grad_m) < tol:
            break

        b_s -= lr * grad_b
        m_s -= lr * grad_m

    m = float(m_s / sigma_x)
    b = float(b_s - m_s * mu_x / sigma_x)
    if track:
        return b, m, np.array(bs_hist), np.array(ms_hist), np.array(loss_hist), mu_x, sigma_x
    return b, m, loss_hist


def evaluate_regression(b, m, x, y):
    """
    Compute MSE, RMSE, and R^2 for a 1D linear model on an evaluation split.
    - Parameters: b (intercept), m (slope), x and y (1D NumPy arrays).
    - Purpose: Measure out-of-sample accuracy in interpretable units.
    """
    preds = m * x + b
    mse = float(np.mean((y - preds) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(1.0 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2))
    return mse, rmse, r2


def fit_multivariate_gd(X, y, lr=0.1, max_iters=25000, tol=1e-7):
    """
    Fit multivariate linear regression with per-feature standardization, gradient-norm
    stopping, and an overflow divergence guard, returning unscaled weights and intercept.
    - Parameters: X (2D NumPy array of shape N x d), y (1D target array), lr, max_iters, tol.
    - Purpose: Extend vectorized gradient descent from 1 feature to d features.
    """
    mu_x = X.mean(axis=0)
    sigma_x = X.std(axis=0)
    Xs = (X - mu_x) / sigma_x
    n, d = Xs.shape
    w_s = np.zeros(d)
    b_s = 0.0

    for step in range(1, max_iters + 1):
        res = y - (Xs @ w_s + b_s)
        loss = float(np.mean(res ** 2))
        if not np.isfinite(loss):
            raise ValueError(f"Diverged at iteration {step} (lr={lr}).")
        grad_b = float(-2.0 * np.mean(res))
        grad_w = -(2.0 / n) * (Xs.T @ res)
        if np.hypot(grad_b, np.linalg.norm(grad_w)) < tol:
            break
        b_s -= lr * grad_b
        w_s -= lr * grad_w

    w = w_s / sigma_x
    b = b_s - float(np.dot(w_s, mu_x / sigma_x))
    return b, w, step


def score_predictions(y_true, y_pred):
    """
    Compute RMSE and R^2 from ground-truth and predicted target vectors.
    - Parameters: y_true, y_pred (1D NumPy arrays).
    - Purpose: Provide consistent comparison metrics across custom and scikit-learn models.
    """
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return rmse, r2


def save_all_figures(x_train, y_train, x_test, y_test, b_ols, m_ols, mse_ols):
    """
    Generate and save all 6 diagnostic plots used in Sections 2, 3, 6, 7, and 8.
    - Parameters: train/test splits and exact OLS benchmark values.
    - Purpose: Keep every visual in figures/ synchronized with the code.
    """
    # Section 2: Train vs. Test scatter plot
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.scatter(x_train, y_train, color="#1f77b4", alpha=0.85, s=48, edgecolors="white", label=f"Train (n={len(x_train)})")
    ax.scatter(x_test, y_test, color="#ff7f0e", marker="D", alpha=0.9, s=52, edgecolors="#222222", label=f"Test (n={len(x_test)})")
    ax.set(title="Raw Dataset: Train vs. Test Split (80/20, seed=42)", xlabel="Feature (x)", ylabel="Target (y)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section2_data_split.png", dpi=150)
    plt.close(fig)

    # Section 3: 3D loss surface + 2D contours
    b_grid = np.linspace(-40.0, 50.0, 120)
    m_grid = np.linspace(0.4, 2.4, 120)
    B, M = np.meshgrid(b_grid, m_grid)
    J = np.mean((y_train - (M[..., None] * x_train + B[..., None])) ** 2, axis=-1)
    min_idx = np.unravel_index(np.argmin(J), J.shape)
    b_min, m_min, mse_min = B[min_idx], M[min_idx], J[min_idx]

    fig = plt.figure(figsize=(12.2, 4.8), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(B, M, J, cmap="viridis", alpha=0.88, edgecolor="none")
    ax1.scatter([b_min], [m_min], [mse_min], color="#d62728", s=70, edgecolors="white")
    ax1.view_init(elev=26, azim=-55)
    ax1.set(title="3D Loss Surface: Convex Quadratic Bowl", xlabel="Intercept (b)", ylabel="Slope (m)", zlabel="MSE J(b, m)")

    ax2 = fig.add_subplot(1, 2, 2)
    levels = [122, 135, 160, 220, 350, 600, 1000, 1700, 2800, 4200]
    cf = ax2.contourf(B, M, J, levels=levels, cmap="viridis", alpha=0.88, extend="both")
    cs = ax2.contour(B, M, J, levels=levels, colors="white", linewidths=0.7, alpha=0.7)
    ax2.clabel(cs, inline=True, fontsize=7.5, fmt="%d")
    ax2.scatter([b_min], [m_min], color="#d62728", marker="*", s=180, edgecolors="white", zorder=5, label="Global minimum")
    fig.colorbar(cf, ax=ax2, pad=0.03, label="MSE")
    ax2.set(title="2D Contours: Unique Global Minimum", xlabel="Intercept (b)", ylabel="Slope (m)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG_DIR / "section3_mse_surface.png", dpi=150)
    plt.close(fig)

    # Section 6: Unscaled canyon & flat MSE curve
    b_u1k, m_u1k, b_u, m_u, loss_u = gradient_descent_unscaled(x_train, y_train, lr=0.0001, num_iterations=1000, track=True)
    B_u, M_u = np.meshgrid(np.linspace(-2.0, 9.0, 140), np.linspace(-0.1, 1.85, 140))
    J_u = np.mean((y_train - (M_u[..., None] * x_train + B_u[..., None])) ** 2, axis=-1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    levels_u = [121, 126, 145, 200, 400, 1000, 2500, 5500]
    cf = ax1.contourf(B_u, M_u, J_u, levels=levels_u, cmap="viridis", alpha=0.85, extend="both")
    cs = ax1.contour(B_u, M_u, J_u, levels=levels_u, colors="white", linewidths=0.7, alpha=0.65)
    ax1.clabel(cs, inline=True, fontsize=7, fmt="%d")
    ax1.plot(b_u, m_u, color="#ff7f0e", linewidth=2.2, label="Unscaled GD path (1,000 steps)")
    ax1.scatter([b_u[0]], [m_u[0]], color="#1f77b4", s=60, edgecolors="white", zorder=5, label="Start (0, 0)")
    ax1.scatter([b_u[-1]], [m_u[-1]], color="#ff7f0e", s=75, edgecolors="#222222", zorder=6, label=f"Stop @ 1k ({b_u[-1]:.2f}, {m_u[-1]:.2f})")
    ax1.scatter([b_ols], [m_ols], color="#d62728", marker="*", s=180, edgecolors="white", zorder=7, label=f"Exact OLS ({b_ols:.2f}, {m_ols:.2f})")
    fig.colorbar(cf, ax=ax1, pad=0.02, label="MSE")
    ax1.set(title="Unscaled Contour Canyon & Stalled Path", xlabel="Intercept (b)", ylabel="Slope (m)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8)

    ax2.plot(np.arange(len(loss_u)), loss_u, color="#ff7f0e", linewidth=2.2, label="Unscaled GD (lr=0.0001)")
    ax2.axhline(mse_ols, color="#d62728", linestyle="--", linewidth=1.6, label=f"Exact OLS MSE ({mse_ols:.2f})")
    ax2.set_yscale("log")
    ax2.set(title="MSE Plunges Early, Then Crawls (Log Scale)", xlabel="Iteration", ylabel="Training MSE (log scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "section6_unscaled_trap.png", dpi=150)
    plt.close(fig)

    # Section 7a: Standardized circular contours + LR comparison
    b_gd, m_gd, bs_h, ms_h, loss_s, mu_x, sigma_x = fit_linear_gd(x_train, y_train, lr=0.1, max_iters=1000, tol=1e-7, track=True)
    xs_tr = (x_train - mu_x) / sigma_x
    bs_opt, ms_opt = y_train.mean(), m_ols * sigma_x
    Bs, Ms = np.meshgrid(np.linspace(-10.0, 95.0, 140), np.linspace(-40.0, 65.0, 140))
    Js = np.mean((y_train - (Ms[..., None] * xs_tr + Bs[..., None])) ** 2, axis=-1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    levels_s = [130, 200, 400, 800, 1600, 3200, 5600]
    cf2 = ax1.contourf(Bs, Ms, Js, levels=levels_s, cmap="viridis", alpha=0.85, extend="both")
    cs2 = ax1.contour(Bs, Ms, Js, levels=levels_s, colors="white", linewidths=0.7, alpha=0.65)
    ax1.clabel(cs2, inline=True, fontsize=7, fmt="%d")
    ax1.plot(bs_h, ms_h, color="#ff7f0e", marker="o", markersize=3.2, linewidth=2.0, label=f"Standardized GD ({len(loss_s)} steps)")
    ax1.scatter([bs_h[0]], [ms_h[0]], color="#1f77b4", s=60, edgecolors="white", zorder=5, label="Start (0, 0)")
    ax1.scatter([bs_opt], [ms_opt], color="#d62728", marker="*", s=180, edgecolors="white", zorder=7, label=f"Exact OLS ({bs_opt:.2f}, {ms_opt:.2f})")
    ax1.set_aspect("equal")
    fig.colorbar(cf2, ax=ax1, pad=0.02, label="MSE")
    ax1.set(title="Standardized Contours: Circular Bowl", xlabel="Standardized Intercept (b_s)", ylabel="Standardized Slope (m_s)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8)

    for lr_val, color, lbl in [
        (0.005, "#1f77b4", "lr = 0.005 (too small)"),
        (0.1, "#2ca02c", "lr = 0.1 (just right)"),
        (1.05, "#d62728", "lr = 1.05 (diverging)"),
    ]:
        _, _, _, _, lh, _, _ = fit_linear_gd(x_train, y_train, lr=lr_val, max_iters=50, tol=1e-12, track=True)
        ax2.plot(np.arange(len(lh)), lh, color=color, linewidth=2.1, label=lbl)

    ax2.axhline(mse_ols, color="#333333", linestyle="--", linewidth=1.4, label=f"Exact OLS MSE ({mse_ols:.2f})")
    ax2.set_yscale("log")
    ax2.set_ylim(100, 1e6)
    ax2.set_xlim(0, 50)
    ax2.set(title="Learning Rate Comparison (Standardized Data)", xlabel="Iteration", ylabel="Training MSE (log scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "section7_contours_and_lr.png", dpi=150)
    plt.close(fig)

    # Section 7b: Converged fit vs. unscaled 1k-iter fit
    x_line = np.linspace(23.0, 72.0, 200)
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=150)
    ax.scatter(x_train, y_train, color="#1f77b4", alpha=0.8, s=44, edgecolors="white", label=f"Train (n={len(x_train)})")
    ax.scatter(x_test, y_test, color="#ff7f0e", marker="D", alpha=0.9, s=48, edgecolors="#222222", label=f"Test (n={len(x_test)})")
    ax.plot(x_line, m_gd * x_line + b_gd, color="#d62728", linewidth=2.4, label=f"Standardized GD (= OLS): y = {m_gd:.3f}x + {b_gd:.2f}")
    ax.plot(x_line, m_u1k * x_line + b_u1k, color="#555555", linestyle="--", linewidth=2.0, label=f"Unscaled 1k GD: y = {m_u1k:.3f}x + {b_u1k:.2f}")
    ax.set(title="Converged Fit vs. Stalled Unscaled Fit", xlabel="Feature (x)", ylabel="Target (y)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "section7_fitted_line.png", dpi=150)
    plt.close(fig)

    # Section 8: Residual diagnostics
    pred_tr, pred_te = m_gd * x_train + b_gd, m_gd * x_test + b_gd
    res_tr, res_te = y_train - pred_tr, y_test - pred_te

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=150)
    ax1.scatter(pred_tr, res_tr, color="#1f77b4", alpha=0.82, s=44, edgecolors="white", label="Train residuals")
    ax1.scatter(pred_te, res_te, color="#ff7f0e", marker="D", alpha=0.9, s=48, edgecolors="#222222", label="Test residuals")
    ax1.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.6)
    ax1.set(title="Residuals vs. Predicted Values", xlabel="Predicted Value (y_hat)", ylabel="Residual (y - y_hat)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    bins = np.linspace(-30, 35, 14)
    ax2.hist(res_tr, bins=bins, color="#1f77b4", alpha=0.72, edgecolor="white", label=f"Train (n={len(res_tr)})")
    ax2.hist(res_te, bins=bins, color="#ff7f0e", alpha=0.75, edgecolor="#222222", label=f"Test (n={len(res_te)})")
    ax2.axvline(0.0, color="#d62728", linestyle="--", linewidth=1.6)
    ax2.set(title="Residual Distribution", xlabel="Residual (y - y_hat)", ylabel="Count")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.5)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "section8_residuals.png", dpi=150)
    plt.close(fig)


def main():
    """
    Execute Sections 2-9 sequentially, printing verified outputs and saving all 6 figures.
    - Parameters: None (reads data.csv from repository root).
    - Purpose: Serve as the reproducible end-to-end driver script for the repository.
    """
    # Section 2: Load and inspect data.csv + reproducible 80/20 split
    data = np.loadtxt(DATA_PATH, delimiter=",")
    x, y = data[:, 0], data[:, 1]
    print("=== Section 2: Dataset & Split ===")
    print(f"N = {len(x)}")
    print(f"x: {x.min():.2f} to {x.max():.2f} (mean={x.mean():.2f}, std={x.std():.2f})")
    print(f"y: {y.min():.2f} to {y.max():.2f} (mean={y.mean():.2f}, std={y.std():.2f})")
    print(f"Pearson r = {np.corrcoef(x, y)[0, 1]:.4f}")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x))
    split_idx = int(0.8 * len(x))
    x_train, y_train = x[idx[:split_idx]], y[idx[:split_idx]]
    x_test, y_test = x[idx[split_idx:]], y[idx[split_idx:]]
    print(f"Train: {len(x_train)} rows | Test: {len(x_test)} rows\n")

    # Section 3: Baseline MSE guesses
    print("=== Section 3: MSE Baseline Guesses ===")
    print(f"MSE at (b=0.0, m=0.0): {compute_mse(0.0, 0.0, x_train, y_train):.2f}")
    print(f"MSE at (b=0.0, m=1.5): {compute_mse(0.0, 1.5, x_train, y_train):.2f}\n")

    # Section 4: Exact OLS ground-truth benchmark
    print("=== Section 4: Ground-Truth Benchmark (OLS) ===")
    x_mean, y_mean = x_train.mean(), y_train.mean()
    m_ols = float(np.sum((x_train - x_mean) * (y_train - y_mean)) / np.sum((x_train - x_mean) ** 2))
    b_ols = float(y_mean - m_ols * x_mean)
    mse_ols = compute_mse(b_ols, m_ols, x_train, y_train)
    m_poly, b_poly = np.polyfit(x_train, y_train, 1)
    print(f"Closed-form OLS : b* = {b_ols:.4f}, m* = {m_ols:.4f}, train MSE = {mse_ols:.4f}")
    print(f"np.polyfit check: b* = {b_poly:.4f}, m* = {m_poly:.4f}")
    print(f"Max parameter diff: {max(abs(b_ols - b_poly), abs(m_ols - m_poly)):.2e}\n")

    # Section 5: Finite-difference gradient check
    print("=== Section 5: Finite-Difference Gradient Check ===")
    eps = 1e-6
    gb, gm = compute_gradients(0.0, 0.0, x_train, y_train)
    num_gb = (compute_mse(eps, 0.0, x_train, y_train) - compute_mse(-eps, 0.0, x_train, y_train)) / (2 * eps)
    num_gm = (compute_mse(0.0, eps, x_train, y_train) - compute_mse(0.0, -eps, x_train, y_train)) / (2 * eps)
    print(f"Analytical gradients at (0, 0): dJ/db = {gb:.4f}, dJ/dm = {gm:.4f}")
    print(f"Numerical  gradients at (0, 0): dJ/db = {num_gb:.4f}, dJ/dm = {num_gm:.4f}")
    print(f"Max difference: {max(abs(gb - num_gb), abs(gm - num_gm)):.2e}\n")

    # Section 6: Unscaled GD convergence trap
    print("=== Section 6: Unscaled Gradient Descent Trap ===")
    for n_iters in (1_000, 10_000, 100_000, 1_000_000):
        b_u, m_u = gradient_descent_unscaled(x_train, y_train, lr=0.0001, num_iterations=n_iters)
        mse_u = compute_mse(b_u, m_u, x_train, y_train)
        pct_off_b = abs(b_u - b_ols) / b_ols * 100
        print(f"iters={n_iters:>9,d}: b = {b_u:.4f} ({pct_off_b:4.1f}% off), m = {m_u:.4f}, train MSE = {mse_u:.4f}")
    X_raw = np.column_stack([np.ones_like(x_train), x_train])
    print(f"cond(X_raw^T X_raw) = {np.linalg.cond(X_raw.T @ X_raw):.1f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        b_div, m_div = gradient_descent_unscaled(x_train, y_train, lr=0.0005, num_iterations=1000)
    print(f"At lr=0.0005 after 1,000 iters: b = {b_div:.2e}, m = {m_div:.2e}\n")

    # Section 7: Standardized GD + divergence guard
    print("=== Section 7: Standardized Gradient Descent ===")
    xs_train = (x_train - x_train.mean()) / x_train.std()
    X_std = np.column_stack([np.ones_like(xs_train), xs_train])
    print(f"cond(X_std^T X_std) = {np.linalg.cond(X_std.T @ X_std):.4f}")
    b_gd, m_gd, loss_hist = fit_linear_gd(x_train, y_train, lr=0.1, max_iters=1000, tol=1e-7)
    mse_gd = compute_mse(b_gd, m_gd, x_train, y_train)
    print(f"Converged in {len(loss_hist)} iterations: b = {b_gd:.6f}, m = {m_gd:.6f}, train MSE = {mse_gd:.4f}")
    print(f"Diff vs OLS: |db| = {abs(b_gd - b_ols):.2e}, |dm| = {abs(m_gd - m_ols):.2e}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fit_linear_gd(x_train, y_train, lr=1.5, max_iters=1000)
    except ValueError as err:
        print(f"Caught expected error -> {err}\n")

    # Section 8: Held-out test evaluation
    print("=== Section 8: Out-of-Sample Evaluation ===")
    b_unscaled, m_unscaled = gradient_descent_unscaled(x_train, y_train, lr=0.0001, num_iterations=1000)
    for name, (b_val, m_val) in [
        ("Mean baseline (y_train.mean)", (float(y_train.mean()), 0.0)),
        ("Unscaled 1,000-iter GD        ", (b_unscaled, m_unscaled)),
        ("Standardized GD (= Exact OLS) ", (b_gd, m_gd)),
    ]:
        te_mse, te_rmse, te_r2 = evaluate_regression(b_val, m_val, x_test, y_test)
        print(f"{name} | Test MSE: {te_mse:6.2f} | Test RMSE: {te_rmse:5.2f} | Test R^2: {te_r2:6.4f}")
    tr_mse, tr_rmse, tr_r2 = evaluate_regression(b_gd, m_gd, x_train, y_train)
    print(f"Standardized GD on Train      | Train MSE: {tr_mse:6.2f} | Train RMSE: {tr_rmse:5.2f} | Train R^2: {tr_r2:6.4f}\n")

    # Section 9: Multivariate extension & scikit-learn check
    print("=== Section 9: Multivariate GD vs. scikit-learn (Diabetes) ===")
    X_d, y_d = load_diabetes(return_X_y=True, scaled=False)
    X_d_tr, X_d_te, y_d_tr, y_d_te = train_test_split(X_d, y_d, test_size=0.2, random_state=42)
    b_mv, w_mv, mv_iters = fit_multivariate_gd(X_d_tr, y_d_tr, lr=0.1, max_iters=25000, tol=1e-7)
    lr_model = LinearRegression().fit(X_d_tr, y_d_tr)
    sgd_model = make_pipeline(
        StandardScaler(),
        SGDRegressor(penalty=None, max_iter=5000, tol=1e-7, eta0=0.01, random_state=42),
    ).fit(X_d_tr, y_d_tr)

    print(f"Diabetes shape: {X_d.shape} | Raw feature std range: [{X_d_tr.std(axis=0).min():.3f}, {X_d_tr.std(axis=0).max():.3f}]")
    print(f"From-scratch MV GD converged in {mv_iters} iterations")
    print(f"Max coef diff vs LinearRegression: {np.max(np.abs(w_mv - lr_model.coef_)):.2e}, intercept diff: {abs(b_mv - lr_model.intercept_):.2e}")
    for label, preds in [
        ("From-scratch GD ", X_d_te @ w_mv + b_mv),
        ("LinearRegression", lr_model.predict(X_d_te)),
        ("SGDRegressor    ", sgd_model.predict(X_d_te)),
    ]:
        rmse, r2 = score_predictions(y_d_te, preds)
        print(f"{label} | Test RMSE: {rmse:.4f} | Test R^2: {r2:.4f}")

    # Regenerate all 6 figures
    save_all_figures(x_train, y_train, x_test, y_test, b_ols, m_ols, mse_ols)
    print(f"\nAll 6 figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
