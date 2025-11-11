import torch
import pandas as pd
import numpy as np
import math
from train_transformer_ridership import (
    TabTransformerPredictorV3,
    get_dataset_loaders,
    DEVICE,
    BUS_CAPACITY,
)

# ----------------------------
# CONFIG
# ----------------------------
MODEL_PATH = "model_best_v3.pt"
OUTPUT_PATH = "next_day_ridership_predictions_direct.csv"
PREDICTION_DATE = "2022-10-02"  # Example next day for prediction

# ----------------------------
# LOAD MODEL AND DATA
# ----------------------------
print("Loading model and dataset...")
dataset, train_loader, val_loader, train_idx, val_idx, route_le = get_dataset_loaders()
hourly = pd.read_csv("processed_data/final_route_hourly_with_holidays_and_hourly_profiles.csv")

n_routes = len(route_le.classes_)
model = TabTransformerPredictorV3(n_routes=n_routes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ----------------------------
# LOAD STATIC FEATURES CORRECTLY
# ----------------------------
route_feats = pd.read_csv("processed_data/final_route_features.csv")

# Use the same columns and scaling as training
route_static_cols = ['route_total_population', 'num_wards', 'num_stops', 'num_trips']

# Recreate the same scaler used during training
from sklearn.preprocessing import StandardScaler
static_scaler = StandardScaler()
static_scaler.fit(route_feats[route_static_cols])
route_feats_scaled = route_feats.copy()
route_feats_scaled[route_static_cols] = static_scaler.transform(route_feats[route_static_cols])

route_idx_map = route_feats_scaled.set_index('route_id')[route_static_cols].to_dict('index')

# ----------------------------
# PREDICT FOR EACH ROUTE + HOUR
# ----------------------------
print("Predicting directly for each available route-hour combination...")

day_map = {
    'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
    'Friday': 4, 'Saturday': 5, 'Sunday': 6
}

predictions = []
grouped = hourly.groupby(["route_id", "hour"])

for (route_id, hour), group in grouped:
    example = group.iloc[-1]
    route_idx_encoded = route_le.transform([int(route_id)])[0]
    dow_value = day_map.get(example["day_of_week"], 0)

    seq_vals = torch.tensor([[example["expected_ridership_adj"]]], dtype=torch.float32).to(DEVICE)
    seq_hours = torch.tensor([[int(example["hour"])]], dtype=torch.long).to(DEVICE)
    seq_dow = torch.tensor([[dow_value]], dtype=torch.long).to(DEVICE)
    seq_weekend = torch.tensor([[example["is_weekend"]]], dtype=torch.float32).unsqueeze(-1).to(DEVICE)
    seq_holiday = torch.tensor([[example["is_holiday"]]], dtype=torch.float32).unsqueeze(-1).to(DEVICE)

    #  Proper static feature vector (scaled)
    if route_id in route_idx_map:
        static_vec = np.array([list(route_idx_map[route_id].values())], dtype=np.float32)
    else:
        static_vec = np.zeros((1, len(route_static_cols)), dtype=np.float32)
    static = torch.tensor(static_vec, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        pred = model(
            torch.tensor([route_idx_encoded]).to(DEVICE),
            static,
            seq_vals,
            seq_hours,
            seq_dow,
            seq_weekend,
            seq_holiday,
        ).cpu().item()

    pred = max(0, pred)
    buses = math.ceil(pred / BUS_CAPACITY)
    predictions.append([route_id, PREDICTION_DATE, hour, round(pred, 2), buses])

# ----------------------------
# SAVE RESULTS
# ----------------------------
pred_df = pd.DataFrame(predictions, columns=["route_id", "date", "hour", "predicted_ridership", "buses_required"])
pred_df.to_csv(OUTPUT_PATH, index=False)
print(f"Predictions saved to {OUTPUT_PATH}")
print(pred_df.head(10))
