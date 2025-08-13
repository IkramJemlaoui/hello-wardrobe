import os, json, torch
import torch.nn as nn
import torch.nn.functional as F

# --- MLP architecture (matches your saved state dict: fc1, fc2, fc3) ---
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        # ensure shape [N,1,28,28] -> flatten
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

BASE = os.path.dirname(os.path.dirname(__file__))  # hello-wardrobe/
MODEL_PATH  = os.path.join(BASE, "artifacts", "model.pt")
LABELS_PATH = os.path.join(BASE, "artifacts", "labels.json")

def load_model(device: str = "cpu") -> nn.Module:
    m = MLP()
    state = torch.load(MODEL_PATH, map_location=device)
    m.load_state_dict(state)        # now keys: fc1, fc2, fc3 match
    m.eval()
    return m

def load_labels():
    with open(LABELS_PATH, "r") as f:
        return json.load(f)

@torch.no_grad()
def predict_top1(img_1x28x28: torch.Tensor):
    """img_1x28x28: torch.Tensor [1,1,28,28] normalized mean=0.5 std=0.5"""
    m = load_model("cpu")
    # flatten for MLP
    x = img_1x28x28.view(img_1x28x28.size(0), -1)
    logits = m(x)
    idx = int(logits.argmax(1).item())
    return load_labels()[idx], idx
