import torch
import torch.nn as nn

DIVERGING_LR = 2.0
STEPS = 30


def make_model_and_data(seed: int = 0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    x = torch.randn(64, 8)
    true_w = torch.randn(8, 1)
    y = x @ true_w + 0.1 * torch.randn(64, 1)
    return model, x, y
