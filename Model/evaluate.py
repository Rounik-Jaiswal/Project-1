# evaluate_model.py
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_transformer_ridership import (
    TabTransformerPredictorV3,
    get_dataset_loaders,
    DEVICE,
    SEQ_LEN,
    BATCH_SIZE
)

# -------------------------
# LOAD DATA AND MODEL
# -------------------------
dataset, train_loader, val_loader, train_idx, val_idx, route_le = get_dataset_loaders(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
n_routes = len(route_le.classes_)
model = TabTransformerPredictorV3(n_routes=n_routes).to(DEVICE)

# Load saved best model
print("Loading model...... ")
model.load_state_dict(torch.load("model_best_v3.pt", map_location=DEVICE))
model.eval()
print("Loaded trained model for evaluation.")

# -------------------------
# EVALUATE
# -------------------------
all_preds = []
all_trues = []

with torch.no_grad():
    for route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target in val_loader:
        route_idxs = route_idxs.to(DEVICE)
        static = static.to(DEVICE)
        seq_vals = seq_vals.to(DEVICE)
        seq_hours = seq_hours.to(DEVICE)
        seq_dow = seq_dow.to(DEVICE)
        seq_weekend = seq_weekend.to(DEVICE)
        seq_holiday = seq_holiday.to(DEVICE)
        target = target.to(DEVICE)

        pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
        all_preds.append(pred.cpu().numpy())
        all_trues.append(target.cpu().numpy())

all_preds = np.vstack(all_preds).flatten()
all_trues = np.vstack(all_trues).flatten()

mae = mean_absolute_error(all_trues, all_preds)
rmse = np.sqrt(mean_squared_error(all_trues, all_preds))
r2 = r2_score(all_trues, all_preds)

print(f"Evaluation Results on Validation Set:")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R^2  : {r2:.4f}")

