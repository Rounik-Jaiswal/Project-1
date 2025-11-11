# train_transformer_ridership.py
import math
import os
import random
from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------------
# CONFIG / PATHS
# -------------------------
DATA_PATHS = {
    "route_features": "processed_data/final_route_features.csv",  # route static features
    "hourly": "processed_data/final_route_hourly_population.csv", # route-hour expected ridership
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
SEQ_LEN = 6     # how many past hours to use to predict the next hour
BATCH_SIZE = 128
NUM_EPOCHS = 100
LR = 1e-3
EMBED_DIM = 32
HIDDEN_DIM = 128
NHEAD = 4
NUM_LAYERS = 2
DROPOUT = 0.1
BUS_CAPACITY = 50       # used later to convert passengers -> buses (adjust as required)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -------------------------
# LOAD DATA
# -------------------------
route_feats = pd.read_csv(DATA_PATHS["route_features"])
hourly = pd.read_csv(DATA_PATHS["hourly"])

# Ensure hour is int 0-23
hourly['hour'] = hourly['hour'].astype(int)

# Basic check: keep only routes present in route_feats
route_ids = route_feats['route_id'].unique()
hourly = hourly[hourly['route_id'].isin(route_ids)].copy()

# -------------------------
# PREPROCESSING
# -------------------------
# Static route features: choose numeric columns to use
route_static_cols = ['route_total_population','num_wards','num_stops','num_trips']
for c in route_static_cols:
    if c not in route_feats.columns:
        # Fallbacks
        route_feats[c] = 0

# Normalize numeric static features
static_scaler = StandardScaler()
route_feats_static_scaled = route_feats.copy()
route_feats_static_scaled[route_static_cols] = static_scaler.fit_transform(route_feats[route_static_cols])

# Encode route_id as label for embedding
route_le = LabelEncoder()
route_feats_static_scaled['route_idx'] = route_le.fit_transform(route_feats_static_scaled['route_id'])

# Map route_idx back to hourly df
route_idx_map = route_feats_static_scaled.set_index('route_id')['route_idx'].to_dict()
hourly['route_idx'] = hourly['route_id'].map(route_idx_map)

# Hourly expected ridership is the target (float)
if 'expected_ridership' not in hourly.columns and 'expected_demand' in hourly.columns:
    hourly['expected_ridership'] = hourly['expected_demand']
hourly['expected_ridership'] = hourly['expected_ridership'].astype(float)

# Build a pivoted dataframe per route with 24 hours per day across days if multiple days exist.
# Your hourly may have only hours with trips; we'll keep rows as is but we need sequences.
hourly_sorted = hourly.sort_values(['route_idx','hour']).reset_index(drop=True)

# -------------------------
# Build sequences dataset
# -------------------------
class RouteHourDataset(Dataset):
    def __init__(self, hourly_df: pd.DataFrame, route_static_df: pd.DataFrame, seq_len=6):
        """
        Construct sequences of length seq_len to predict next-hour expected_ridership.
        This assumes hourly_df contains multiple hours per route (0-23 or subset).
        We create sequences where there are contiguous hours for a route.
        """
        self.seq_len = seq_len

        # Map route_idx -> static features vector
        static_cols = route_static_cols
        static_map = {}
        for _, row in route_static_df.iterrows():
            static_map[row['route_idx']] = row[static_cols].values.astype(np.float32)

        self.samples = []

        # group by route_idx
        for r_idx, g in hourly_df.groupby('route_idx'):
            # sort by hour (if day info present this should be by datetime — here by hour)
            g = g.sort_values('hour').reset_index(drop=True)
            vals = g['expected_ridership'].values.astype(np.float32)
            hours = g['hour'].values.astype(int)

            # We attempt to create sequences of contiguous hours, but GTFS may miss hours.
            # We'll create sequences from adjacent rows (so only hours with scheduled trips).
            for i in range(len(vals) - seq_len):
                seq_vals = vals[i:i+seq_len]                   # shape (seq_len,)
                seq_hours = hours[i:i+seq_len]                 # shape (seq_len,)
                target = vals[i+seq_len]                       # predict next hour
                self.samples.append({
                    'route_idx': int(r_idx),
                    'static': static_map[int(r_idx)],         # static features
                    'seq_vals': seq_vals,
                    'seq_hours': seq_hours,
                    'target': float(target)
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (s['route_idx'], s['static'], s['seq_vals'], s['seq_hours'], s['target'])

# create dataset
dataset = RouteHourDataset(hourly_sorted, route_feats_static_scaled, seq_len=SEQ_LEN)

# split train/val
n = len(dataset)
n_train = int(0.8 * n)
indices = list(range(n))
random.shuffle(indices)
train_idx = indices[:n_train]
val_idx = indices[n_train:]

train_subset = torch.utils.data.Subset(dataset, train_idx)
val_subset = torch.utils.data.Subset(dataset, val_idx)

def collate_fn(batch):
    # batch: list of tuples (route_idx, static, seq_vals, seq_hours, target)
    route_idxs = torch.tensor([b[0] for b in batch], dtype=torch.long)
    static = torch.tensor([b[1] for b in batch], dtype=torch.float32)  # (B, static_dim)
    seq_vals = torch.tensor([b[2] for b in batch], dtype=torch.float32)  # (B, seq_len)
    seq_hours = torch.tensor([b[3] for b in batch], dtype=torch.long)    # (B, seq_len)
    target = torch.tensor([b[4] for b in batch], dtype=torch.float32).unsqueeze(-1)  # (B,1)
    return route_idxs, static, seq_vals, seq_hours, target

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# -------------------------
# MODEL: Tabular/Time Transformer
# -------------------------
class TabTransformerPredictor(nn.Module):
    def __init__(self, n_routes, route_emb_dim=EMBED_DIM, static_dim=len(route_static_cols),
                 seq_len=SEQ_LEN, seq_val_dim=1, hour_emb_dim=8,
                 d_model=HIDDEN_DIM, nhead=NHEAD, nlayers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.route_emb = nn.Embedding(n_routes, route_emb_dim)
        self.hour_emb = nn.Embedding(24, hour_emb_dim)  # hour of day 0-23
        # project seq values + hour emb + route emb per step
        per_step_input_dim = seq_val_dim + hour_emb_dim + route_emb_dim
        self.step_proj = nn.Linear(per_step_input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward= d_model*2, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

        # static feature projection
        self.static_proj = nn.Linear(static_dim, d_model)

        # final head maps aggregated transformer output + static to prediction
        self.out = nn.Sequential(
            nn.Linear(d_model*2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, route_idxs, static_feats, seq_vals, seq_hours):
        """
        route_idxs: (B,)
        static_feats: (B, static_dim)
        seq_vals: (B, seq_len)  - numeric past ridership values
        seq_hours: (B, seq_len) - hour indices (0-23)
        """
        B = seq_vals.shape[0]
        route_e = self.route_emb(route_idxs)                       # (B, route_emb)
        hour_e = self.hour_emb(seq_hours)                          # (B, seq_len, hour_emb)
        # expand route embedding across seq_len
        route_e_exp = route_e.unsqueeze(1).expand(-1, seq_vals.size(1), -1)  # (B, seq_len, route_emb)
        seq_vals_unsq = seq_vals.unsqueeze(-1)                     # (B, seq_len, 1)
        step_in = torch.cat([seq_vals_unsq, hour_e, route_e_exp], dim=-1)  # (B, seq_len, per_step_input_dim)
        step_proj = self.step_proj(step_in)                        # (B, seq_len, d_model)

        # Transformer expects (S, B, E)
        x = step_proj.permute(1,0,2)   # (seq_len, B, d_model)
        x_enc = self.transformer_encoder(x)  # (seq_len, B, d_model)
        # Pool along time dimension (mean)
        x_pooled = x_enc.mean(dim=0)   # (B, d_model)

        # static
        static_proj = self.static_proj(static_feats)  # (B, d_model)

        # concat and predict
        cat = torch.cat([x_pooled, static_proj], dim=-1)  # (B, d_model*2)
        out = self.out(cat)   # (B,1)
        return out

# Instantiate model
n_routes = len(route_le.classes_)
model = TabTransformerPredictor(n_routes=n_routes).to(DEVICE)

# Loss & Optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

# -------------------------
# TRAIN / VAL LOOP
# -------------------------
def train_one_epoch():
    model.train()
    total_loss = 0.0
    for route_idxs, static, seq_vals, seq_hours, target in train_loader:
        route_idxs = route_idxs.to(DEVICE)
        static = static.to(DEVICE)
        seq_vals = seq_vals.to(DEVICE)
        seq_hours = seq_hours.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()
        pred = model(route_idxs, static, seq_vals, seq_hours)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * route_idxs.size(0)
    return total_loss / len(train_loader.dataset)

def evaluate(loader):
    model.eval()
    total_loss = 0.0
    preds = []
    trues = []
    with torch.no_grad():
        for route_idxs, static, seq_vals, seq_hours, target in loader:
            route_idxs = route_idxs.to(DEVICE)
            static = static.to(DEVICE)
            seq_vals = seq_vals.to(DEVICE)
            seq_hours = seq_hours.to(DEVICE)
            target = target.to(DEVICE)
            pred = model(route_idxs, static, seq_vals, seq_hours)
            loss = criterion(pred, target)
            total_loss += loss.item() * route_idxs.size(0)
            preds.append(pred.cpu().numpy())
            trues.append(target.cpu().numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)
    rmse = np.sqrt(np.mean((preds - trues)**2))
    return total_loss / len(loader.dataset), rmse, preds, trues

def train_model():
    best_val_rmse = 1e12
    for epoch in range(1, NUM_EPOCHS+1):
        train_loss = train_one_epoch()
        val_loss, val_rmse, _, _ = evaluate(val_loader)
        scheduler.step(val_loss)
        print(f"Epoch {epoch:03d} | Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} | Val RMSE {val_rmse:.2f}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "model_best.pt")
            print("  Saved best model.")



# To re train the model run train_model() function

