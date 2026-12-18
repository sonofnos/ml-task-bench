import torch

from .common import DIVERGING_LR, STEPS, make_model_and_data


def train_loop(seed: int = 0):
    model, x, y = make_model_and_data(seed)
    opt = torch.optim.SGD(model.parameters(), lr=DIVERGING_LR)
    losses = []
    for _ in range(STEPS):
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(loss.item())
    return losses
