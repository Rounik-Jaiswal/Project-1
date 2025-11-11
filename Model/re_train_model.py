import torch

from train_transformer_ridership import (
    TabTransformerPredictorV3,
    get_dataset_loaders,
    train_model,
    DEVICE
)

# Get dataset, loaders, and route encoder
dataset, train_loader, val_loader, train_idx, val_idx, route_le = get_dataset_loaders(seq_len=6, batch_size=128)

print("Done.....")
n_routes = len(route_le.classes_)
model = TabTransformerPredictorV3(n_routes=n_routes).to(DEVICE)

print("Training started......")
train_model()
print("Trained......")

model.load_state_dict(torch.load("model_best_v3.pt"))
print("Saved......")
model.eval()
