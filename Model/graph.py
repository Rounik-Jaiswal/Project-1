import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_transformer_ridership import (
    get_dataset_loaders,
    TabTransformerPredictorV3,
    DEVICE,
    EMBED_DIM,
    HIDDEN_DIM,
    NHEAD,
    NUM_LAYERS,
    DROPOUT
)

# ---------------- CONFIG ----------------
MODEL_PATH = "model_best_v3.pt"
OUT_DIR = "Result plot"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- LOAD DATA & MODEL ----------------
print("Loading dataset and model...")
dataset, train_loader, val_loader, train_idx, val_idx, route_le = get_dataset_loaders()

n_routes = len(route_le.classes_)
model = TabTransformerPredictorV3(
    n_routes=n_routes,
    route_emb_dim=EMBED_DIM,
    static_dim=4,
    d_model=HIDDEN_DIM,
    nhead=NHEAD,
    nlayers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------- EVALUATE ON VALIDATION SET ----------------
preds, trues = [], []
with torch.no_grad():
    for route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target in val_loader:
        route_idxs = route_idxs.to(DEVICE)
        static = static.to(DEVICE)
        seq_vals = seq_vals.to(DEVICE)
        seq_hours = seq_hours.to(DEVICE)
        seq_dow = seq_dow.to(DEVICE)
        seq_weekend = seq_weekend.to(DEVICE)
        seq_holiday = seq_holiday.to(DEVICE)

        pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
        preds.append(pred.cpu().numpy())
        trues.append(target.cpu().numpy())

preds = np.vstack(preds).flatten()
trues = np.vstack(trues).flatten()

# ---------------- METRICS ----------------
mae = mean_absolute_error(trues, preds)
rmse = mean_squared_error(trues, preds, squared=False)
r2 = r2_score(trues, preds)

print(f"\nModel Evaluation:")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# ---------------- 1. LINE PLOT (Sample Sequence) ----------------
# We'll just take the first 300 validation samples for visualization
plt.figure(figsize=(10,6))
plt.plot(trues[:300], label="Actual", linestyle='--')
plt.plot(preds[:300], label="Predicted", alpha=0.7)
plt.title("Predicted vs Actual (Sample Validation Sequence)")
plt.xlabel("Sample Index (hour-wise)")
plt.ylabel("Ridership")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "predicted_vs_actual_line.png"), dpi=300)
plt.show()

# ---------------- 2. SCATTER PLOT ----------------
plt.figure(figsize=(7,7))
plt.scatter(trues, preds, alpha=0.4)
max_val = max(trues.max(), preds.max())
plt.plot([0, max_val], [0, max_val], 'r--', label="Ideal y=x")
plt.title("Predicted vs Actual Scatter Plot")
plt.xlabel("Actual Ridership")
plt.ylabel("Predicted Ridership")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "scatter_pred_vs_actual.png"), dpi=300)
plt.show()

# ---------------- 3. ERROR DISTRIBUTION ----------------
errors = preds - trues
plt.figure(figsize=(8,6))
plt.hist(errors, bins=50, color="teal", alpha=0.7, edgecolor='black')
plt.title("Error Distribution (Predicted - Actual)")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "error_distribution.png"), dpi=300)
plt.show()

print(f"\nPlots saved in '{OUT_DIR}'")



# 1. Model Performance Bar Chart

models = ["Linear Regression", "Random Forest", "Gradient Boosting", "Transformer"]
mae = [447.2539, 224.3250, 162, 138.0870]   
rmse = [664.4334, 379.8323, 227, 273.1970]
r2 = [0.8261, 0.9432, 0.9697, 0.9705]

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
plt.savefig("Result plot/model_performance.png")
plt.close()
