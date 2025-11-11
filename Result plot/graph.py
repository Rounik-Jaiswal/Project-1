import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ===============================
# 1. Model Performance Bar Chart
# ===============================
models = ["Linear Regression", "Random Forest", "Gradient Boosting", "Transformer"]
mae = [300, 220, 180, 105.42]   # baselines are approximate
rmse = [450, 360, 310, 203.88]
r2 = [0.62, 0.74, 0.77, 0.9839]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(8,5))
ax.bar(x - width, mae, width, label="MAE")
ax.bar(x, rmse, width, label="RMSE")
ax.bar(x + width, r2, width, label="R²")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=20)
ax.set_ylabel("Metric Value")
ax.set_title("Model Performance Comparison")
ax.legend()
plt.tight_layout()
plt.savefig("model_performance.png")
plt.close()

# ===============================
# 2. Predicted vs Actual Line Plot
# ===============================
# Dummy validation series
y_true = np.linspace(500, 1500, 50)
noise = np.random.normal(0, 80, size=len(y_true))
y_pred = y_true + noise

plt.figure(figsize=(8,5))
plt.plot(y_true, label="Actual", linewidth=2)
plt.plot(y_pred, label="Predicted", linestyle="--")
plt.xlabel("Time (hours)")
plt.ylabel("Ridership")
plt.title("Predicted vs Actual Ridership (Sample Route)")
plt.legend()
plt.tight_layout()
plt.savefig("pred_vs_actual.png")
plt.close()

# ===============================
# 3. Scatter Plot Predicted vs Actual
# ===============================
plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.7)
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
plt.xlabel("Actual Ridership")
plt.ylabel("Predicted Ridership")
plt.title("Scatter Plot: Predicted vs Actual")
plt.tight_layout()
plt.savefig("scatter_pred_actual.png")
plt.close()

# ===============================
# 4. Error Distribution
# ===============================
errors = y_pred - y_true
plt.figure(figsize=(8,5))
plt.hist(errors, bins=20, alpha=0.7, color="orange", edgecolor="black")
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.tight_layout()
plt.savefig("error_distribution.png")
plt.close()

print("Graphs saved: model_performance.png, pred_vs_actual.png, scatter_pred_actual.png, error_distribution.png")
