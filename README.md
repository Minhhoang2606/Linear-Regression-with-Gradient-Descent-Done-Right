# Linear Regression with Gradient Descent, Done Right

> **Full Article:** *(Coming soon on Hashnode — link placeholder)*

A refreshed, technically rigorous companion repository to the article **"Linear Regression with Gradient Descent, Done Right (and Why Most Tutorials Quietly Fail to Converge)."**

While 1D linear regression has an exact closed-form solution (Ordinary Least Squares), it is the ideal sandbox for testing whether an iterative optimizer truly works. Benchmarking against exact OLS exposes a classic flaw in unscaled gradient descent tutorials: even when the MSE curve drops sharply and looks flat, the intercept `b` can remain **~99% off** after 1,000 iterations due to an ill-conditioned loss surface.

---

## Key Results Summary (`80/20` Split, `seed=42` on `data.csv`)

| Method | Iterations | Intercept (`b`) | Slope (`m`) | Train MSE | Test RMSE | Test $R^2$ | Condition Number |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mean Baseline (`y_train.mean()`)** | — | `73.1441` | `0.0000` | — | `12.61` | `-0.0270` | — |
| **Unscaled GD (`lr=0.0001`)** | `1,000` | `0.0704` (`98.7%` off) | `1.4827` | `120.9803` | `8.91` | `0.4869` | `65,191.9` |
| **Standardized GD (`lr=0.1`)** | **`96`** | **`5.4207`** | **`1.3780`** | **`119.8764`** | **`8.56`** | **`0.5264`** | **`1.0`** |
| **Exact Closed-Form OLS** | — | `5.4207` | `1.3780` | `119.8764` | `8.56` | `0.5264` | — |

*(On the full 100-row dataset without a split, unscaled 1,000-iter GD stops at `b = 0.0889` vs. true OLS `b* = 7.9910`, `98.9%` off.)*

---

## Repository Structure

- [`linear_regression_gd.ipynb`](linear_regression_gd.ipynb) — Executed Jupyter Notebook matching every step of the article with inline plots.
- [`linear_regression_gd.py`](linear_regression_gd.py) — Standalone Python 3 script that reproduces all benchmark metrics (including the `scikit-learn` Diabetes comparison) and regenerates every image in `figures/`.
- [`data.csv`](data.csv) — Original 100-row synthetic 2-column dataset.
- [`figures/`](figures/) — Generated diagnostic figures (train/test split, 3D/2D convex MSE surface, unscaled trajectory canyon, standardized circular contours & learning-rate curves, fitted lines, and residual diagnostics).
- [`requirements.txt`](requirements.txt) — Python package dependencies.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the standalone script (prints all metrics & regenerates figures/)
python linear_regression_gd.py

# 3. Or open the interactive notebook
jupyter notebook linear_regression_gd.ipynb
```

---

## Credits & Inspiration

- Revisits and critiques Siraj Raval's YouTube tutorial [**"How to Do Linear Regression using Gradient Descent"**](https://www.youtube.com/watch?v=XdM6ER7zTLk) and its companion repository [`llSourcell/linear_regression_live`](https://github.com/llSourcell/linear_regression_live).
- The synthetic dataset `data.csv` originates from Matt Nedrich's [`GradientDescentExample`](https://github.com/mattnedrich/GradientDescentExample).
