# train_transformer_ridership_v3_modular.py
import math
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -------------------------
# CONFIG
# -------------------------
DATA_PATHS = {
    "route_features": "processed_data/final_route_features.csv",
    "hourly": "processed_data/final_route_hourly_with_holidays_and_hourly_profiles.csv",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
SEQ_LEN = 6
BATCH_SIZE = 128
NUM_EPOCHS = 40
LR = 1e-3
EMBED_DIM = 32
HIDDEN_DIM = 128
NHEAD = 4
NUM_LAYERS = 2
DROPOUT = 0.1
BUS_CAPACITY = 50

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -------------------------
# DATASET CLASS
# -------------------------
route_static_cols = ['route_total_population','num_wards','num_stops','num_trips']

class RouteHourDataset(Dataset):
    def __init__(self, hourly_df: pd.DataFrame, route_static_df: pd.DataFrame, seq_len=SEQ_LEN):
        self.seq_len = seq_len
        static_cols = route_static_cols
        self.samples = []

        # Map route_idx -> static vector
        static_map = {r_idx: row[static_cols].values.astype(np.float32) 
                      for r_idx, row in route_static_df.set_index('route_idx').iterrows()}

        # Group by route
        for r_idx, g in hourly_df.groupby('route_idx'):
            g = g.sort_values('hour').reset_index(drop=True)
            vals = g['expected_ridership_adj'].values.astype(np.float32)
            hours = g['hour'].values.astype(int)
            dow = g['day_of_week_int'].values.astype(int)
            weekend = g['is_weekend'].values.astype(float)
            holiday = g['is_holiday'].values.astype(float)

            for i in range(len(vals) - seq_len):
                seq_vals = vals[i:i+seq_len]
                seq_hours = hours[i:i+seq_len]
                seq_dow = dow[i:i+seq_len]
                seq_weekend = weekend[i:i+seq_len]
                seq_holiday = holiday[i:i+seq_len]
                target = vals[i+seq_len]
                self.samples.append({
                    'route_idx': int(r_idx),
                    'static': static_map[int(r_idx)],
                    'seq_vals': seq_vals,
                    'seq_hours': seq_hours,
                    'seq_dow': seq_dow,
                    'seq_weekend': seq_weekend,
                    'seq_holiday': seq_holiday,
                    'target': float(target)
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (s['route_idx'], s['static'], s['seq_vals'], s['seq_hours'],
                s['seq_dow'], s['seq_weekend'], s['seq_holiday'], s['target'])

# -------------------------
# MODEL CLASS
# -------------------------
class TabTransformerPredictorV3(nn.Module):
    def __init__(self, n_routes, route_emb_dim=EMBED_DIM, static_dim=len(route_static_cols),
                 seq_len=SEQ_LEN, seq_val_dim=1, hour_emb_dim=8, dow_emb_dim=8,
                 d_model=HIDDEN_DIM, nhead=NHEAD, nlayers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.route_emb = nn.Embedding(n_routes, route_emb_dim)
        self.hour_emb = nn.Embedding(24, hour_emb_dim)
        self.dow_emb = nn.Embedding(7, dow_emb_dim)

        per_step_input_dim = seq_val_dim + hour_emb_dim + dow_emb_dim + 2 + route_emb_dim
        self.step_proj = nn.Linear(per_step_input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=d_model*2, dropout=dropout,
                                                   batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.static_proj = nn.Linear(static_dim, d_model)

        self.out = nn.Sequential(
            nn.Linear(d_model*2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model,1)
        )

    def forward(self, route_idxs, static_feats, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday):
        route_e = self.route_emb(route_idxs)
        hour_e = self.hour_emb(seq_hours)
        dow_e = self.dow_emb(seq_dow)

        route_e_exp = route_e.unsqueeze(1).expand(-1, seq_vals.size(1), -1)
        seq_vals_unsq = seq_vals.unsqueeze(-1)
        step_in = torch.cat([seq_vals_unsq, hour_e, dow_e, seq_weekend, seq_holiday, route_e_exp], dim=-1)
        step_proj = self.step_proj(step_in)

        x_enc = self.transformer_encoder(step_proj)
        x_pooled = x_enc.mean(dim=1)

        static_proj = self.static_proj(static_feats)
        cat = torch.cat([x_pooled, static_proj], dim=-1)
        out = self.out(cat)
        return out

# -------------------------
# HELPER FUNCTIONS
# -------------------------
def collate_fn(batch):
    static = torch.tensor(np.array([b[1] for b in batch]), dtype=torch.float32)
    seq_vals = torch.tensor(np.array([b[2] for b in batch]), dtype=torch.float32)
    seq_hours = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.long)
    seq_dow = torch.tensor(np.array([b[4] for b in batch]), dtype=torch.long)
    seq_weekend = torch.tensor(np.array([b[5] for b in batch]), dtype=torch.float32).unsqueeze(-1)
    seq_holiday = torch.tensor(np.array([b[6] for b in batch]), dtype=torch.float32).unsqueeze(-1)
    route_idxs = torch.tensor([b[0] for b in batch], dtype=torch.long)
    target = torch.tensor(np.array([b[7] for b in batch]), dtype=torch.float32).unsqueeze(-1)
    return route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target

def load_data():
    # Load CSVs
    route_feats = pd.read_csv(DATA_PATHS["route_features"])
    hourly = pd.read_csv(DATA_PATHS["hourly"])
    hourly['hour'] = hourly['hour'].astype(int)
    hourly = hourly[hourly['route_id'].isin(route_feats['route_id'].unique())].copy()
    hourly['expected_ridership_adj'] = hourly['expected_ridership_adj'].astype(float)
    hourly['day_of_week_int'] = pd.Categorical(hourly['day_of_week'],
                                              categories=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']).codes

    # Preprocess static features
    for c in route_static_cols:
        if c not in route_feats.columns:
            route_feats[c] = 0
    static_scaler = StandardScaler()
    route_feats_static_scaled = route_feats.copy()
    route_feats_static_scaled[route_static_cols] = static_scaler.fit_transform(route_feats[route_static_cols])
    route_le = LabelEncoder()
    route_feats_static_scaled['route_idx'] = route_le.fit_transform(route_feats_static_scaled['route_id'])
    route_idx_map = route_feats_static_scaled.set_index('route_id')['route_idx'].to_dict()
    hourly['route_idx'] = hourly['route_id'].map(route_idx_map)

    return hourly, route_feats_static_scaled, route_le

def get_dataset_loaders(seq_len=SEQ_LEN, batch_size=BATCH_SIZE, val_split=0.2):
    print("running get_dataset_loaders.....")
    hourly, route_feats_static_scaled, route_le = load_data()
    dataset = RouteHourDataset(hourly, route_feats_static_scaled, seq_len=seq_len)
    n = len(dataset)
    n_train = int((1-val_split)*n)
    indices = list(range(n))
    random.shuffle(indices)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_idx), batch_size=batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_idx), batch_size=batch_size,
                            shuffle=False, collate_fn=collate_fn)
    return dataset, train_loader, val_loader, train_idx, val_idx, route_le

def buses_from_passengers(passengers, capacity=BUS_CAPACITY):
    return int(math.ceil(passengers / max(1, capacity)))

# -------------------------
# TRAINING FUNCTION
# # -------------------------
# def train_model(model, train_loader, val_loader, num_epochs=NUM_EPOCHS, lr=LR):
#     print(f"Starting training on {len(train_loader.dataset)} samples with {len(val_loader.dataset)} validation samples...")
#     criterion = nn.MSELoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=lr)
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
#     best_val_rmse = 1e12

#     for epoch in range(1, num_epochs+1):
#         # Train
#         model.train()
#         total_loss = 0
#         for route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target in train_loader:
#             route_idxs = route_idxs.to(DEVICE)
#             static = static.to(DEVICE)
#             seq_vals = seq_vals.to(DEVICE)
#             seq_hours = seq_hours.to(DEVICE)
#             seq_dow = seq_dow.to(DEVICE)
#             seq_weekend = seq_weekend.to(DEVICE)
#             seq_holiday = seq_holiday.to(DEVICE)
#             target = target.to(DEVICE)

#             optimizer.zero_grad()
#             pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
#             loss = criterion(pred, target)
#             loss.backward()
#             optimizer.step()
#             total_loss += loss.item() * route_idxs.size(0)

#         # Eval
#         model.eval()
#         total_val_loss = 0
#         preds, trues = [], []
#         with torch.no_grad():
#             for route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target in val_loader:
#                 route_idxs = route_idxs.to(DEVICE)
#                 static = static.to(DEVICE)
#                 seq_vals = seq_vals.to(DEVICE)
#                 seq_hours = seq_hours.to(DEVICE)
#                 seq_dow = seq_dow.to(DEVICE)
#                 seq_weekend = seq_weekend.to(DEVICE)
#                 seq_holiday = seq_holiday.to(DEVICE)
#                 target = target.to(DEVICE)

#                 pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
#                 total_val_loss += nn.MSELoss()(pred, target).item() * route_idxs.size(0)
#                 preds.append(pred.cpu().numpy())
#                 trues.append(target.cpu().numpy())
#         preds = np.vstack(preds)
#         trues = np.vstack(trues)
#         val_rmse = np.sqrt(np.mean((preds-trues)**2))
#         scheduler.step(total_val_loss/len(val_loader.dataset))
#         print(f"Epoch {epoch} | Train Loss: {total_loss/len(train_loader.dataset):.4f} | Val RMSE: {val_rmse:.4f}")

#         # Save best model
#         if val_rmse < best_val_rmse:
#             best_val_rmse = val_rmse
#             torch.save(model.state_dict(), "model_best_v3.pt")
#             print("  Saved best model.")

route_feats = pd.read_csv(DATA_PATHS["route_features"])
hourly = pd.read_csv(DATA_PATHS["hourly"])
hourly['hour'] = hourly['hour'].astype(int)

# Keep only routes present in route_feats
route_ids = route_feats['route_id'].unique()
hourly = hourly[hourly['route_id'].isin(route_ids)].copy()

# Target column
hourly['expected_ridership_adj'] = hourly['expected_ridership_adj'].astype(float)

# Encode day_of_week as integer
hourly['day_of_week_int'] = pd.Categorical(hourly['day_of_week'],categories=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']).codes


route_static_cols = ['route_total_population','num_wards','num_stops','num_trips']
for c in route_static_cols:
    if c not in route_feats.columns:
        route_feats[c] = 0

static_scaler = StandardScaler()
route_feats_static_scaled = route_feats.copy()
route_feats_static_scaled[route_static_cols] = static_scaler.fit_transform(route_feats[route_static_cols])

route_le = LabelEncoder()
route_feats_static_scaled['route_idx'] = route_le.fit_transform(route_feats_static_scaled['route_id'])
route_idx_map = route_feats_static_scaled.set_index('route_id')['route_idx'].to_dict()
hourly['route_idx'] = hourly['route_id'].map(route_idx_map)

dataset = RouteHourDataset(hourly, route_feats_static_scaled, seq_len=SEQ_LEN)
n = len(dataset)
n_train = int(0.8 * n)
indices = list(range(n))
random.shuffle(indices)
train_idx = indices[:n_train]
val_idx = indices[n_train:]

train_subset = torch.utils.data.Subset(dataset, train_idx)
val_subset = torch.utils.data.Subset(dataset, val_idx)


train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

n_routes = len(route_le.classes_)
model = TabTransformerPredictorV3(n_routes=n_routes).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

def train_one_epoch():
    model.train()
    total_loss = 0.0
    for i, (route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target) in enumerate(train_loader):
        route_idxs = route_idxs.to(DEVICE)
        static = static.to(DEVICE)
        seq_vals = seq_vals.to(DEVICE)
        seq_hours = seq_hours.to(DEVICE)
        seq_dow = seq_dow.to(DEVICE)
        seq_weekend = seq_weekend.to(DEVICE)
        seq_holiday = seq_holiday.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()
        pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * route_idxs.size(0)

        if i % 500 == 0:
            print(f"  Batch {i}/{len(train_loader)} | Current batch loss: {loss.item():.4f}")

    return total_loss / len(train_loader.dataset)

def evaluate(loader):
    model.eval()
    total_loss = 0.0
    preds = []
    trues = []
    with torch.no_grad():
        for route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday, target in loader:
            route_idxs = route_idxs.to(DEVICE)
            static = static.to(DEVICE)
            seq_vals = seq_vals.to(DEVICE)
            seq_hours = seq_hours.to(DEVICE)
            seq_dow = seq_dow.to(DEVICE)
            seq_weekend = seq_weekend.to(DEVICE)
            seq_holiday = seq_holiday.to(DEVICE)
            target = target.to(DEVICE)

            pred = model(route_idxs, static, seq_vals, seq_hours, seq_dow, seq_weekend, seq_holiday)
            loss = criterion(pred, target)
            total_loss += loss.item() * route_idxs.size(0)
            preds.append(pred.cpu().numpy())
            trues.append(target.cpu().numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)
    rmse = np.sqrt(np.mean((preds - trues)**2))
    return total_loss / len(loader.dataset), rmse, preds, trues

# -------------------------
# TRAINING START
# -------------------------

def train_model():
    print(f"Starting training on {len(train_loader.dataset)} samples with {len(val_loader.dataset)} validation samples...")

    best_val_rmse = 1e12
    for epoch in range(1, NUM_EPOCHS+1):
        train_loss = train_one_epoch()
        val_loss, val_rmse, _, _ = evaluate(val_loader)
        scheduler.step(val_loss)
        print(f"Epoch {epoch:03d} | Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} | Val RMSE {val_rmse:.2f}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "model_best_v3.pt")
            print("  Saved best model.")

    print("Training complete!")